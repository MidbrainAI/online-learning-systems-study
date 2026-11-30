# Online Learning for LLMs: A Systems Study

[![arXiv: submitted (local PDF)](https://img.shields.io/badge/arXiv-submitted-b31b1b.svg)](paper/online_learning_for_llms_a_systems_study.pdf)

Jesper Derehag, MidBrain · [jesper@midbrain.ai](mailto:jesper@midbrain.ai)

[Read the paper (PDF)](paper/online_learning_for_llms_a_systems_study.pdf) · [LaTeX source](paper/online_learning_for_llms_a_systems_study.tex) · [MidBrain Research](https://www.midbrain.ai/#research) · [MidBrain Memory](https://memory.midbrain.ai/)

Companion repository for **Online Learning for LLMs: A Systems Study**. The paper measures what happens when an inference server keeps the activations from a response and reuses them to update a LoRA adapter. In a matched benchmark on NVIDIA A10G GPUs, the online update took about one-third less time from request to usable adapter than replay on a separate trainer, while increasing peak GPU memory on the inference server.

For the broader motivation, see [Continual learning](https://www.midbrain.ai/blog/continual-learning) from MidBrain Research. The benchmark code, input fixtures, and recorded results are included here; no MidBrain account is needed.

## Experiments

| Run | Artifacts |
| --- | --- |
| [`20261130T091326Z`](experiments/results/20261130T091326Z) | Paper results: matched offline and online response updates, from raw request to the next usable adapter. Includes the input corpus, per-interaction measurements, and correctness checks. |
| [`20261125T155322Z`](experiments/results/20261125T155322Z) | Earlier A10G control: identical sequential replay versus retaining activations, measured from prepared GPU inputs through optimizer completion. |

The paper's table comes from `raw-response.json` in the first run. For elapsed times, sum the six request times in each `timing` block and average the four totals for each response length and arm. Trainer phases are nested inside the inference server's RPC interval. For peak serving memory, take the maximum `serving_peak_bytes` across those same requests and divide by `2**30`.

The input fixtures use six passages and their first questions from the [SQuAD v1.1 training set](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json) (Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). The fixtures format the passages and questions as prompts and add recorded 16- and 64-token continuations. The adapted fixtures are distributed under the same license.

## Running the benchmark

The paper run used two Linux hosts, each with one NVIDIA A10G (EC2 `g5.xlarge`), Python 3.10, NVIDIA driver 580.126.09, and the PyTorch 2.6.0 CUDA 12.4 wheel. Use two hosts with BF16-capable CUDA GPUs and sufficient memory for the retained-activation run. The commands below download the [pinned public Qwen2.5-1.5B revision](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) without credentials.

From a fresh checkout, run on **both hosts**:

```sh
cd experiments
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python - <<'PY'
from huggingface_hub import snapshot_download
from deployment import REVISION

snapshot_download(
    "Qwen/Qwen2.5-1.5B",
    revision=REVISION,
    allow_patterns=["config.json", "generation_config.json", "*.safetensors",
                    "tokenizer*.json", "vocab.json", "merges.txt"],
    token=False,
)
PY
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
```

On the trainer, set `TRAINER_PRIVATE_IP` to its private address and restrict port 8765 to the inference host. The benchmark HTTP server assumes a trusted private peer.

```sh
python deployment.py server --host "$TRAINER_PRIVATE_IP" --threads 2 \
  --root results/rerun/trainer --raw-response --raw-text --continuation greedy --delays 0
```

On the inference host, set `TRAINER_PRIVATE_IP` to the same trainer address:

```sh
mkdir -p results/rerun
python raw_response.py --peer "http://$TRAINER_PRIVATE_IP:8765" \
  --records results/20261130T091326Z/distill-records.json \
  --output results/rerun/raw-response.json
```

To rerun the earlier retain/replay control on one GPU host, use the same environment:

```sh
mkdir -p results/rerun
for length in 16 64; do
  python local_reuse.py --model Qwen/Qwen2.5-1.5B \
    --records "results/20261125T155322Z/reuse-$length.json" \
    --output "results/rerun/reuse-$length-report.json"
done
```

## Building the paper

With a standard TeX Live installation, run `pdflatex` twice on `online_learning_for_llms_a_systems_study.tex` from `paper/`. The compiled bibliography is included; the bibliography databases are also available if rebuilding it with BibTeX.
