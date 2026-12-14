"""Bits por byte de um checkpoint num arquivo de texto.

    python scripts/evaluate.py --checkpoint moe_ativos.pt --texto test.txt \\
        --tokenizador corpus/tokenizer_16k/tokenizer.json

O checkpoint é o {nome}.pt salvo pelo notebook 02_semana2_moe_e_modificacao.ipynb
(os mesmos arquivos de logs/hashes.md). Ele não guarda a configuração: a variante
(vanilla, MoE ou RMSNorm + SwiGLU) e a dimensão oculta saem dos próprios pesos, e o
modelo é montado como no notebook (seções 12, 14 e 15).

O texto segue o formato do corpus (documentos separados por uma linha com
<|endoftext|>); um arquivo sem separador vira um documento só. A conta é a mesma
da validação durante o treino: janelas de 256 tokens sem sobreposição,
BPB = soma das losses (nats) / (ln 2 * bytes dos tokens avaliados).
"""
import argparse
import hashlib
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from llms_from_scratch.ch03 import MultiHeadAttention
from llms_from_scratch.ch04 import GELU, GPTModel
from tokenizers import Tokenizer

GPT_CONFIG = {
    "vocab_size": 16000,
    "context_length": 256,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
}
TOP_K = 2                      # todos os MoE do notebook usam top-2; não dá para tirar dos pesos
SEP = "\n<|endoftext|>\n"      # separador de documentos nos arquivos .txt


class MHASDPA(MultiHeadAttention):
    """Mesma atenção do livro, calculada com F.scaled_dot_product_attention (seção 12.3)."""
    def forward(self, x):
        b, n, _ = x.shape
        q = self.W_query(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.dropout.p if self.training else 0.0)
        return self.out_proj(ctx.transpose(1, 2).reshape(b, n, self.d_out))


class MoE(nn.Module):
    """Roteamento da seção 14, sem a loss de balanceamento (só usada no treino)."""
    def __init__(self, emb_dim, n_especialistas, top_k, hidden_dim):
        super().__init__()
        self.n_especialistas, self.top_k = n_especialistas, top_k
        self.roteador = nn.Linear(emb_dim, n_especialistas, bias=False)
        self.especialistas = nn.ModuleList(
            nn.Sequential(nn.Linear(emb_dim, hidden_dim), GELU(), nn.Linear(hidden_dim, emb_dim))
            for _ in range(n_especialistas))

    def forward(self, x):
        b, t, d = x.shape
        x_flat = x.reshape(b * t, d)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.roteador(x_flat.float())                    # roteador em fp32
        pesos, idx = logits.softmax(dim=-1).topk(self.top_k, dim=-1)
        pesos = pesos / pesos.sum(dim=-1, keepdim=True)
        saida = torch.zeros_like(x_flat)
        for e, especialista in enumerate(self.especialistas):
            token, slot = torch.where(idx == e)
            if token.numel() == 0:
                continue
            y = especialista(x_flat[token]) * pesos[token, slot].unsqueeze(-1)
            saida.index_add_(0, token, y.to(saida.dtype))
        return saida.view(b, t, d)


class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.fc3 = nn.Linear(hidden_dim, emb_dim, bias=False)

    def forward(self, x):
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


def carregar_modelo(caminho, device):
    """Monta a variante que os pesos descrevem e carrega o checkpoint (strict)."""
    # weights_only: o checkpoint vem de fora; não executa pickle arbitrário
    ck = torch.load(caminho, map_location="cpu", weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    d = GPT_CONFIG["emb_dim"]
    model = GPTModel(GPT_CONFIG)
    for blk in model.trf_blocks:
        blk.att.__class__ = MHASDPA
    if "trf_blocks.0.ff.roteador.weight" in sd:
        n_esp = sd["trf_blocks.0.ff.roteador.weight"].shape[0]
        hidden = sd["trf_blocks.0.ff.especialistas.0.0.weight"].shape[0]
        for blk in model.trf_blocks:
            blk.ff = MoE(d, n_esp, TOP_K, hidden)
        variante = f"MoE, {n_esp} especialistas, top-{TOP_K}, dimensão oculta {hidden}"
    elif "trf_blocks.0.ff.fc1.weight" in sd:
        hidden = sd["trf_blocks.0.ff.fc1.weight"].shape[0]
        for blk in model.trf_blocks:
            blk.norm1, blk.norm2, blk.ff = RMSNorm(d), RMSNorm(d), SwiGLU(d, hidden)
        model.final_norm = RMSNorm(d)
        variante = f"RMSNorm + SwiGLU, dimensão oculta {hidden}"
    else:
        variante = "vanilla"
    model.load_state_dict(sd)
    return model.to(device).eval(), variante, ck.get("passo")


def tokenizar(tokenizer, caminho, eot_id, tamanho_lote=1000):
    """Como a pré-tokenização do notebook: cada documento seguido de <|endoftext|>."""
    with open(caminho, encoding="utf-8") as f:
        docs = [d for d in f.read().split(SEP) if d.strip()]
    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for enc in tokenizer.encode_batch(docs[i:i + tamanho_lote]):
            pedacos.append(np.asarray(enc.ids + [eot_id], dtype=np.int64))
    return torch.from_numpy(np.concatenate(pedacos))


@torch.no_grad()
def avaliar(model, ids, bytes_por_token, ctx, batch_size, device):
    """Loss média por token e BPB, com as janelas do val_loader do notebook
    (GPTDatasetTokens com stride = contexto, sem embaralhar, último lote incompleto incluído)."""
    n = len(range(0, len(ids) - ctx, ctx))
    xs, ys = ids[:n * ctx].view(n, ctx), ids[1:n * ctx + 1].view(n, ctx)
    amp = device.type == "cuda"
    soma_loss, n_tokens, n_bytes = 0.0, 0, 0
    for i in range(0, n, batch_size):
        xb, yb = xs[i:i + batch_size], ys[i:i + batch_size]
        n_bytes += bytes_por_token[yb].sum().item()
        n_tokens += yb.numel()
        xb, yb = xb.to(device), yb.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(xb)
        soma_loss += F.cross_entropy(logits.float().flatten(0, 1), yb.flatten(), reduction="sum").item()
    return soma_loss / n_tokens, soma_loss / (math.log(2) * n_bytes), n_tokens


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--texto", required=True)
    ap.add_argument("--tokenizador", required=True, help="tokenizer_16k/tokenizer.json do pacote do corpus")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(args.tokenizador)
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    # Bytes UTF-8 de cada token decodificado sozinho; <|endoftext|> conta como 1 (a quebra de linha)
    bytes_por_token = torch.tensor([len(tokenizer.decode([i], skip_special_tokens=False).encode("utf-8"))
                                    for i in range(tokenizer.get_vocab_size())])
    bytes_por_token[eot_id] = 1

    model, variante, passo = carregar_modelo(args.checkpoint, device)
    ids = tokenizar(tokenizer, args.texto, eot_id)
    loss, bpb, n_tokens = avaliar(model, ids, bytes_por_token, GPT_CONFIG["context_length"],
                                  args.batch_size, device)

    print(f"checkpoint: {args.checkpoint} ({variante}, passo {passo})")
    print(f"sha256:     {sha256(args.checkpoint)}")
    print(f"texto:      {args.texto} ({len(ids):,} tokens, {n_tokens:,} avaliados)")
    print(f"loss:       {loss:.4f} nats/token | perplexidade: {math.exp(loss):.1f}")
    print(f"BPB:        {bpb:.4f}")


if __name__ == "__main__":
    main()
