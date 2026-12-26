"""Self-contained Qwen3-Embedding transformer modules for NPU-friendly ONNX export.

Works with torch >= 1.5 (opset 11/12), no `transformers` or `safetensors` package required:
weights are read directly from Hugging Face `model.safetensors` (BF16) via numpy.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class SafeTensorsBF16:
    def __init__(self, path: str | Path):
        self.f = open(path, "rb")
        (hl,) = struct.unpack("<Q", self.f.read(8))
        self.hdr = json.loads(self.f.read(hl))
        self.base = 8 + hl

    def tensor(self, name: str) -> torch.Tensor:
        m = self.hdr[name]
        off0, off1 = m["data_offsets"]
        self.f.seek(self.base + off0)
        raw = self.f.read(off1 - off0)
        if m["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
            arr = (u << 16).view(np.float32).reshape(tuple(m["shape"])).copy()
            return torch.from_numpy(arr)
        if m["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(tuple(m["shape"])).copy()
            return torch.from_numpy(arr)
        raise ValueError(f"unsupported dtype {m['dtype']} for {name}")

    def linear_w(self, name: str) -> torch.Tensor:
        # HF stores [out, in]; store [in, out] for clean 2D MatMul constants
        return self.tensor(name).t().contiguous()


class RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight.clone(), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        v = torch.mean(x * x, dim=-1, keepdim=True) + self.eps
        inv = 1.0 / torch.sqrt(v)
        return (x * inv) * self.weight


class Qwen3Config:
    def __init__(self, model_dir: str | Path):
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        self.hidden = int(cfg["hidden_size"])
        self.inter = int(cfg["intermediate_size"])
        self.nh = int(cfg["num_attention_heads"])
        self.nkv = int(cfg["num_key_value_heads"])
        self.hd = int(cfg.get("head_dim", self.hidden // self.nh))
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.theta = float(cfg.get("rope_theta", 1000000))
        self.nlayers = int(cfg.get("num_hidden_layers", 28))
        self.vocab_size = int(cfg["vocab_size"])
        self.eos_token_id = int(cfg.get("eos_token_id", 151643))


class Qwen3Block(nn.Module):
    """Exact eager Qwen3 decoder layer (without embeddings or final norm)."""

    def __init__(self, st: SafeTensorsBF16, cfg: Qwen3Config, idx: int, seq: int):
        super().__init__()
        self.seq, self.nh, self.nkv, self.hd = seq, cfg.nh, cfg.nkv, cfg.hd
        self.eps = cfg.eps
        p = f"model.layers.{idx}."
        # Qwen3-Embedding checkpoint keys have no leading "model." prefix (fall back if present)
        p_real = p if f"{p}input_layernorm.weight" in st.hdr else f"layers.{idx}."
        self.ln1 = RMSNorm(st.tensor(p_real + "input_layernorm.weight"), self.eps)
        self.ln2 = RMSNorm(st.tensor(p_real + "post_attention_layernorm.weight"), self.eps)
        self.qn = RMSNorm(st.tensor(p_real + "self_attn.q_norm.weight"), self.eps)
        self.kn = RMSNorm(st.tensor(p_real + "self_attn.k_norm.weight"), self.eps)
        self.wq = nn.Parameter(st.linear_w(p_real + "self_attn.q_proj.weight"), requires_grad=False)
        self.wk = nn.Parameter(st.linear_w(p_real + "self_attn.k_proj.weight"), requires_grad=False)
        self.wv = nn.Parameter(st.linear_w(p_real + "self_attn.v_proj.weight"), requires_grad=False)
        self.wo = nn.Parameter(st.linear_w(p_real + "self_attn.o_proj.weight"), requires_grad=False)
        self.wg = nn.Parameter(st.linear_w(p_real + "mlp.gate_proj.weight"), requires_grad=False)
        self.wu = nn.Parameter(st.linear_w(p_real + "mlp.up_proj.weight"), requires_grad=False)
        self.wd = nn.Parameter(st.linear_w(p_real + "mlp.down_proj.weight"), requires_grad=False)
        inv_freq = 1.0 / (cfg.theta ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        pos = torch.arange(0, seq, dtype=torch.float32)
        ang = pos[:, None] * inv_freq[None, :]
        ang_full = torch.cat((ang, ang), dim=-1)
        self.register_buffer("cos_t", ang_full.cos()[None, None, :, :].contiguous())
        self.register_buffer("sin_t", ang_full.sin()[None, None, :, :].contiguous())

    def rope(self, x):
        half = self.hd // 2
        x1 = torch.narrow(x, 3, 0, half)
        x2 = torch.narrow(x, 3, half, half)
        return x * self.cos_t + torch.cat((-x2, x1), dim=3) * self.sin_t

    def rep_kv(self, t):
        b, k, s, d = t.shape
        u = t.unsqueeze(2)
        return torch.cat([u, u], dim=2).reshape(b, self.nh, s, d)

    def attn_core(self, h, add_mask):
        q = torch.matmul(h, self.wq).view(1, self.seq, self.nh, self.hd)
        k = torch.matmul(h, self.wk).view(1, self.seq, self.nkv, self.hd)
        v = torch.matmul(h, self.wv).view(1, self.seq, self.nkv, self.hd)
        qr = self.rope(self.qn(q).transpose(1, 2))
        kr = self.rope(self.kn(k).transpose(1, 2))
        vr = self.rep_kv(v.transpose(1, 2))
        scores = torch.matmul(qr, self.rep_kv(kr).transpose(2, 3)) / math.sqrt(self.hd) + add_mask
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, vr).transpose(1, 2).reshape(1, self.seq, self.nh * self.hd)
        return torch.matmul(ctx, self.wo)

    def mlp_core(self, h2):
        g = torch.matmul(h2, self.wg)
        u = torch.matmul(h2, self.wu)
        return torch.matmul(g * torch.sigmoid(g) * u, self.wd)

    def forward(self, x, add_mask):
        x = x + self.attn_core(self.ln1(x), add_mask)
        return x + self.mlp_core(self.ln2(x))


class AttnHalf(nn.Module):
    """NPU half-block 1: input is normalized h = ln1(x) and additive mask -> attention output (before residual Add)."""

    def __init__(self, blk: Qwen3Block):
        super().__init__()
        self.seq, self.nh, self.nkv, self.hd = blk.seq, blk.nh, blk.nkv, blk.hd
        self.wq = nn.Parameter(blk.wq.data.clone(), requires_grad=False)
        self.wk = nn.Parameter(blk.wk.data.clone(), requires_grad=False)
        self.wv = nn.Parameter(blk.wv.data.clone(), requires_grad=False)
        self.wo = nn.Parameter(blk.wo.data.clone(), requires_grad=False)
        self.qn = RMSNorm(blk.qn.weight.data, blk.qn.eps)
        self.kn = RMSNorm(blk.kn.weight.data, blk.kn.eps)
        self.register_buffer("cos_t", blk.cos_t.data.clone())
        self.register_buffer("sin_t", blk.sin_t.data.clone())

    def rope(self, x):
        half = self.hd // 2
        x1 = torch.narrow(x, 3, 0, half)
        x2 = torch.narrow(x, 3, half, half)
        return x * self.cos_t + torch.cat((-x2, x1), dim=3) * self.sin_t

    def rep_kv(self, t):
        u = t.unsqueeze(2)
        return torch.cat([u, u], dim=2).reshape(1, self.nh, self.seq, self.hd)

    def forward(self, h, attn_mask):
        q = torch.matmul(h, self.wq).view(1, self.seq, self.nh, self.hd)
        k = torch.matmul(h, self.wk).view(1, self.seq, self.nkv, self.hd)
        v = torch.matmul(h, self.wv).view(1, self.seq, self.nkv, self.hd)
        qr = self.rope(self.qn(q).transpose(1, 2))
        kr = self.rope(self.kn(k).transpose(1, 2))
        vr = self.rep_kv(v.transpose(1, 2))
        scores = torch.matmul(qr, self.rep_kv(kr).transpose(2, 3)) / math.sqrt(self.hd) + attn_mask
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, vr).transpose(1, 2).reshape(1, self.seq, self.nh * self.hd)
        return torch.matmul(ctx, self.wo)


class MlpHalf(nn.Module):
    """NPU half-block 2: input is normalized h2 = ln2(x1) -> plain MLP output (before residual Add)."""

    def __init__(self, blk: Qwen3Block):
        super().__init__()
        self.wg = nn.Parameter(blk.wg.data.clone(), requires_grad=False)
        self.wu = torch.nn.Parameter(blk.wu.data.clone(), requires_grad=False)
        self.wd = torch.nn.Parameter(blk.wd.data.clone(), requires_grad=False)

    def forward(self, h2):
        g = torch.matmul(h2, self.wg)
        u = torch.matmul(h2, self.wu)
        return torch.matmul(g * torch.sigmoid(g) * u, self.wd)
