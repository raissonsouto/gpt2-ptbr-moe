# GPT-2 PT-BR MoE

GPT-2 trained from scratch on Portuguese academic text, for the Large Language Models course of the Graduate Program in Computer Science (PPGCC) at the Federal University of Campina Grande (UFCG).

The central question is: **what does a Mixture of Experts (MoE) gain over a dense model at the same scale and with the same token budget?** Starting from the GPT-2 implemented in Sebastian Raschka's [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch) ([code](https://github.com/rasbt/LLMs-from-scratch)), the project optimizes the training pipeline and compares the dense vanilla model against two MoE variants and one additional architecture change. Every model is trained for one epoch (~27M tokens) on the introductions of 23,026 UFCG academic works.

## Experiments

| Run | Config | Model | Question |
| --- | --- | --- | --- |
| 1 | `vanilla` | GPT-2 from the book with the optimized pipeline (fp16 + GradScaler, `scaled_dot_product_attention`, fused AdamW, `torch.compile`) | Baseline. How much throughput and memory do the optimizations save? |
| 2 | `moe_ativos` | FFN → MoE, 8 experts of hidden size 512, top-2: **same active parameters** per token as the vanilla model | Does MoE improve quality at the same cost per token? |
| 3 | `moe_totais` | FFN → MoE, 8 experts of hidden size 128, top-2: **same total parameters** as the vanilla model | Does MoE keep quality with 1/4 of the FFN per token? |
| 4 | `rmsnorm_swiglu` | LayerNorm → RMSNorm and GELU FFN → SwiGLU (hidden size 688, same parameters) | Does a Llama-style block help at this scale? |
| ablation | `moe_sem_aux` | Run 2 without the load-balancing loss | Does the auxiliary loss prevent expert collapse? |

All runs use the 16k BPE reference tokenizer, the same token budget (1,675 steps of 64 × 256 tokens), the same learning rate schedule and the same fixed seed, which also fixes the batch order.

The MoE layer (section 14 of the notebook) uses a linear router computed in fp32, top-k routing with renormalized weights and the Switch Transformer load-balancing loss (α = 0.01). No tokens are dropped (no capacity factor).

## Base configuration

| Hyperparameter | Value |
| --- | --- |
| Layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 256 |
| Context length | 256 |
| Vocabulary | 16,000 (reference tokenizer) |
| Parameters | 11.4M (vanilla) |
| Training budget | 1 epoch, ~27M tokens |
| Optimizer | AdamW (weight decay 0.1 on matrices only), linear warmup (5%) + cosine decay from 4e-4 to 4e-5, gradient clipping at 1.0 |

See [`configs/base.yaml`](configs/base.yaml). The configs document the experiments; the notebook sets the same values in its own cells.

## Reproducing

The corpus is not versioned: it is the course package `corpus_ufcg_introducoes_alunos.zip`, with `train.txt` and `val.txt` (20,722 / 1,152 documents, stratified by center), per-document metadata in `.parquet` (center, program, type, year, `sigla_centro`) and the reference tokenizer in `tokenizer_16k/`. The test split is released only after the final deadline. The notebook downloads the package by its Drive ID (`ID_DRIVE_PROFESSOR`) or uses it already unpacked in `corpus/`.

All experiments run on a free Colab T4 GPU. Open [`notebooks/02_semana2_moe_e_modificacao.ipynb`](notebooks/02_semana2_moe_e_modificacao.ipynb) in Colab and run all cells. This is the notebook that produced every result in `logs/` and in the paper: it trains the five configurations and writes logs, figures, samples and the checkpoints to Google Drive. If the session drops, run it again: each run resumes from its last checkpoint.

Each experiment is one call to `treinar(...)` in its own section of the notebook. To run a single experiment, first run sections 1–12 (setup, data, training loop and the pipeline benchmark, which also defines `limpar()` and `novo_modelo()`), then:

| Experiment | Notebook section | Command (in the cell) |
| --- | --- | --- |
| Benchmark (200 steps per optimization) | 12.1–12.6 | `treinar(model, "bench_<otimização>", max_passos=200, benchmark=True, ...)` |
| 1 · `vanilla` | 13 | `treinar(model, "vanilla", amp=True, fused=True)` |
| 2 · `moe_ativos` | 14 (MoE class), then 14.2 | `treinar(model, "moe_ativos", amp=True, fused=True)` |
| 3 · `moe_totais` | 14 (MoE class), then 14.3 | `treinar(model, "moe_totais", amp=True, fused=True)` |
| ablation · `moe_sem_aux` | 14 (MoE class), then 14.4 | `treinar(model, "moe_sem_aux", amp=True, fused=True, alpha_aux=0.0)` |
| 4 · `rmsnorm_swiglu` | 14 (MoE class), then 15 | `treinar(model, "rmsnorm_swiglu", amp=True, fused=True)` |
| Results, expert analysis, hashes | 16–19 | needs the checkpoints of the runs above |
| BPB of a text file (test set) | 20 | set `TEXTO`, run the cell |

A run whose `<nome>.pt` already exists in the Drive folder resumes from it (and does nothing if it is finished). To train it again from scratch, delete `<nome>.pt` and `<nome>_log.csv` first.

Bits per byte of a checkpoint on a text file (the test set, once released), with the same windows and byte count as the validation during training:

```sh
pip install -r requirements.txt
pip install --no-deps llms-from-scratch

python scripts/evaluate.py --checkpoint checkpoints/moe_ativos.pt --texto corpus/test.txt \
    --tokenizador corpus/tokenizer_16k/tokenizer.json
```

The script rebuilds the architecture (vanilla, MoE or RMSNorm + SwiGLU) from the checkpoint's weights, so it takes any of the checkpoints below.

## Contents

| Path | Description |
| --- | --- |
| `configs/` | One configuration file per experiment, on top of `base.yaml` (documentation; the notebook does not read them). |
| `scripts/` | `evaluate.py`: bits per byte of a checkpoint on a text file. |
| `notebooks/` | `01`: week 1, pipeline benchmark and first vanilla run. `02_semana2`: all runs, results and expert analysis (final results). |
| `logs/` | Versioned logs: training, benchmarks, expert analysis, samples and the MoE layer tests. Every number in the paper comes from them or from the saved notebook outputs. |
| `paper/` | Paper in SBC format. |

## Checkpoints

The checkpoints are the training checkpoints saved by the notebook (weights, optimizer and training state), attached to the [`checkpoints` release](https://github.com/raissonsouto/gpt2-ptbr-moe/releases/tag/checkpoints) of this repository. Download them and check their hashes before use:

```sh
mkdir -p checkpoints
for f in vanilla.pt moe_ativos.pt moe_totais.pt rmsnorm_swiglu.pt moe_sem_aux.pt SHA256SUMS; do
  curl -L -o checkpoints/$f \
    https://github.com/raissonsouto/gpt2-ptbr-moe/releases/download/checkpoints/$f
done
(cd checkpoints && sha256sum -c SHA256SUMS)
```

They are pickled PyTorch files: load them with `torch.load(path, weights_only=True)`, as `scripts/evaluate.py` does. Their SHA-256 hashes, from [`logs/hashes.md`](logs/hashes.md):

| Model | File | SHA-256 |
| --- | --- | --- |
| Vanilla | `vanilla.pt` | `5eada008625f23a3f09fbc6c8e058434396d2bea55a64a656c5b71bdc15b6521` |
| MoE (same active params) | `moe_ativos.pt` | `2146171549bafdb7261412fb9241dc5b195137b6bfaf6ccd937b065786093c31` |
| MoE (same total params) | `moe_totais.pt` | `dacbdf25edf064053b3f2e7a4e0e87e709a869f5328dd9e967abe0b3ce198f75` |
| RMSNorm + SwiGLU | `rmsnorm_swiglu.pt` | `a3b23de8394d20e08f6247999006b41e1f3d6e34f8809032b17847823cc1bfac` |
| MoE without load balancing (ablation) | `moe_sem_aux.pt` | `878c9f43430735259f6b93a90e5433b8b54640c7d7a52ea5e3a874c9bd2bd6fa` |
