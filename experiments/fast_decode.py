"""Batch-one Qwen2 decode for Transformers 4.49.0; no compilation or fallback."""
import torch
from transformers import StaticCache


class FastDecoder:
    """Private KV storage; prepare once before every run (including after capture)."""

    def __init__(self, base_model, max_cache_length, device, dtype):
        self.model = base_model
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = dtype
        self.capacity = max_cache_length
        self.cache = StaticCache(config=base_model.config, max_batch_size=1,
                                 max_cache_len=max_cache_length,
                                 device=self.device, dtype=dtype)
        self.token = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.position = torch.zeros(1, device=self.device, dtype=torch.long)
        self.position_ids = self.position.view(1, 1)
        self.slots = torch.arange(max_cache_length, device=self.device)
        self.mask = torch.empty((1, 1, 1, max_cache_length),
                                device=self.device, dtype=dtype)
        self.graph = None
        self.prepared = False
        self.pointers = tuple(p.data_ptr() for p in self.model.parameters())

    @torch.inference_mode()
    def prepare(self, prefill_cache, first_token, prompt_length, *, first_logits=None):
        """Copy detached dynamic KV; first_token is output #0, shape [1,1].

        Optional first_logits [1,1,vocab] makes audit logits cover all outputs.
        The caller owns prefill and may retain its hidden states for backward.
        """
        if not 0 < prompt_length < self.capacity:
            raise ValueError("prompt_length must be positive and below capacity")
        if first_token.shape != (1, 1) or first_token.device != self.device:
            raise ValueError("first_token must be device-resident [1,1]")
        layers = prefill_cache.to_legacy_cache()
        if len(layers) != len(self.cache.key_cache):
            raise ValueError("KV layer count mismatch")
        for i, (key, value) in enumerate(layers):
            for src, dst in ((key, self.cache.key_cache[i]),
                             (value, self.cache.value_cache[i])):
                if src.shape != dst[:, :, :prompt_length].shape or src.dtype != self.dtype:
                    raise ValueError("KV shape/dtype mismatch")
                dst.zero_()
                dst[:, :, :prompt_length].copy_(src.detach())
        self.token.copy_(first_token)
        self.position.fill_(prompt_length)
        self.prompt_length = prompt_length
        self.first_logits = None if first_logits is None else first_logits.detach()
        self.prepared = True

    def _step(self):
        # Explicit additive mask avoids SDPA's data-dependent mask inference.
        self.mask.copy_(torch.where(self.slots <= self.position,
                                   0., torch.finfo(self.dtype).min))
        out = self.model.model(input_ids=self.token, past_key_values=self.cache,
                               cache_position=self.position, position_ids=self.position_ids,
                               attention_mask=self.mask, use_cache=True, return_dict=True)
        self.scores = self.model.lm_head(out.last_hidden_state).float()
        self.token.copy_(self.scores.argmax(-1))
        self.position.add_(1)

    @torch.inference_mode()
    def capture(self):
        """Capture one fixed-shape step. Errors propagate; prepare again afterwards."""
        if self.device.type != "cuda":
            raise RuntimeError("CUDA graph explicitly unavailable on CPU")
        if not self.prepared:
            raise RuntimeError("prepare before capture")
        token = self.token.clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.token.copy_(token)
                self.position.fill_(self.prompt_length)
                self._step()
            self.token.copy_(token)
            self.position.fill_(self.prompt_length)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._step()
        self.graph_scores = self.scores
        self.graph = graph
        self.prepared = False

    @torch.inference_mode()
    def run(self, output_tokens, forced_tokens=None, *, use_graph=True, audit_logits=False):
        """Return (tokens [1,N] on device, logits [1,N,V] or None).

        Exactly N outputs, including the prefill-selected first token, N-1 steps.
        forced_tokens must already be device int64 [1,N]; it includes output #0.
        """
        if not self.prepared:
            raise RuntimeError("prepare required before each run")
        if output_tokens < 1 or self.prompt_length + output_tokens - 1 > self.capacity:
            raise ValueError("output count exceeds cache capacity")
        if use_graph and self.graph is None:
            raise RuntimeError("capture required; no silent eager fallback")
        if tuple(p.data_ptr() for p in self.model.parameters()) != self.pointers:
            raise RuntimeError("parameter storage replaced; rebuild decoder and graph")
        if audit_logits and self.first_logits is None:
            raise ValueError("audit requires first_logits in prepare")
        if forced_tokens is not None:
            if (forced_tokens.shape != (1, output_tokens) or
                    forced_tokens.device != self.device or forced_tokens.dtype != torch.long):
                raise ValueError("forced_tokens must be device int64 [1,N]")
            self.token.copy_(forced_tokens[:, :1])
        tokens = torch.empty((1, output_tokens), device=self.device, dtype=torch.long)
        tokens[:, :1].copy_(self.token)
        logits = [self.first_logits.clone()] if audit_logits else None
        for i in range(1, output_tokens):
            if use_graph:
                self.graph.replay()
            else:
                self._step()
            if audit_logits:
                logits.append((self.graph_scores if use_graph else self.scores).clone())
            if forced_tokens is not None:
                self.token.copy_(forced_tokens[:, i:i+1])
            tokens[:, i:i+1].copy_(self.token)
        self.prepared = False
        return tokens, torch.cat(logits, dim=1) if audit_logits else None
