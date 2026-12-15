# GPT-2 PT-BR MoE

What does a Mixture of Experts (MoE) gain over a dense GPT-2 at the same scale and token budget? The GPT-2 of Raschka's [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch) is trained from scratch on a Colab T4 for one epoch (~27M tokens) of UFCG academic introductions. LLM course, PPGCC/UFCG. Paper: [`paper/main.pdf`](paper/main.pdf).

## Experiments

All runs: 4 layers, 4 heads, d = 256, context 256, 16k reference BPE, 1,675 steps of 64 × 256 tokens, AdamW with warmup and cosine decay (4e-4 → 4e-5), clipping 1.0, seed 123, and the optimized pipeline (fp16, SDPA, fused AdamW, `torch.compile`). [`configs/`](configs/) documents each run; the notebook sets the same values.

| Run | Config | Change from the vanilla |
| --- | --- | --- |
| 1 | `vanilla` | none (11.4M parameters) |
| 2 | `moe_ativos` | FFN → 8 experts (h = 512), top-2: same active parameters |
| 2b | `moe_sem_aux` | run 2 without the load-balancing loss |
| 3 | `moe_totais` | FFN → 8 experts (h = 128), top-2: same total parameters |
| 4 | `rmsnorm_swiglu` | RMSNorm + SwiGLU (h = 688), same parameters |

## Reproducing

Needs the course corpus (`corpus_ufcg_introducoes_alunos.zip`, not versioned) and a Colab T4. In [`notebooks/02_semana2_moe_e_modificacao.ipynb`](notebooks/02_semana2_moe_e_modificacao.ipynb), run sections 1–12 (setup, data, training loop) and the MoE layer cell of section 14, then one cell per experiment:

| Run | Section | Command |
| --- | --- | --- |
| Benchmark | 12.1–12.6 | `treinar(model, "bench_<opt>", max_passos=200, benchmark=True, ...)` |
| 1 | 13 | `treinar(model, "vanilla", amp=True, fused=True)` |
| 2 | 14.2 | `treinar(model, "moe_ativos", amp=True, fused=True)` |
| 2b | 14.4 | `treinar(model, "moe_sem_aux", amp=True, fused=True, alpha_aux=0.0)` |
| 3 | 14.3 | `treinar(model, "moe_totais", amp=True, fused=True)` |
| 4 | 15 | `treinar(model, "rmsnorm_swiglu", amp=True, fused=True)` |
| Analysis | 16–19 | uses the checkpoints above |

A run resumes from `<nome>.pt` on Drive; delete it and `<nome>_log.csv` to retrain. Every number in the paper comes from [`logs/`](logs/).

## Checkpoints and test BPB

The checkpoints are in the [`checkpoints` release](https://github.com/raissonsouto/gpt2-ptbr-moe/releases/tag/checkpoints). Download, verify and evaluate:

```sh
pip install -r requirements.txt && pip install --no-deps llms-from-scratch
mkdir -p checkpoints && cd checkpoints
for f in vanilla.pt moe_ativos.pt moe_totais.pt rmsnorm_swiglu.pt moe_sem_aux.pt SHA256SUMS; do
  curl -LO https://github.com/raissonsouto/gpt2-ptbr-moe/releases/download/checkpoints/$f
done
sha256sum -c SHA256SUMS && cd ..
python scripts/evaluate.py --checkpoint checkpoints/moe_ativos.pt \
    --texto corpus/test.txt --tokenizador corpus/tokenizer_16k/tokenizer.json
```

`evaluate.py` loads with `weights_only=True`, rebuilds the architecture from the weights and uses the same windows as the validation. SHA-256, also in [`logs/hashes.md`](logs/hashes.md):

| Run | File | SHA-256 |
| --- | --- | --- |
| 1 | `vanilla.pt` | `5eada008625f23a3f09fbc6c8e058434396d2bea55a64a656c5b71bdc15b6521` |
| 2 | `moe_ativos.pt` | `2146171549bafdb7261412fb9241dc5b195137b6bfaf6ccd937b065786093c31` |
| 2b | `moe_sem_aux.pt` | `878c9f43430735259f6b93a90e5433b8b54640c7d7a52ea5e3a874c9bd2bd6fa` |
| 3 | `moe_totais.pt` | `dacbdf25edf064053b3f2e7a4e0e87e709a869f5328dd9e967abe0b3ce198f75` |
| 4 | `rmsnorm_swiglu.pt` | `a3b23de8394d20e08f6247999006b41e1f3d6e34f8809032b17847823cc1bfac` |
