#!/usr/bin/env python3
"""Export 56 half-block ONNX graphs (Attention half + MLP half per layer) + calibration sets.

Run on an x86 Linux machine with torch (>=1.5) and numpy installed (onnxruntime optional for pre-check).
Token IDs are pre-tokenized by scripts/gen_calib_ids.py (so this script does not need transformers).

Important design notes:
  - Each half-block ONNX is exported into its OWN subdirectory. With `use_external_data_format=True`,
    torch names external weight files after tensor names (`wq`, `wk`, ...), so exporting multiple
    graphs into the same directory overwrites earlier models' weights on disk.
  - CPU handles residual Add and RMSNorm in FP32. Therefore NBG inputs are the clean, normalized
    `ln1(x)` and `ln2(x1)` activations (not raw token embeddings), and calibration .npy files use
    the exact FP32 distributions produced by running the full 28-layer FP32 model on real texts.
  - Pad rows in calibration tensors are replaced with the last (valid EOS) row so pad-specific
    outliers do not skew per-tensor fixed-point positions (`fl`).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen3_graph import Qwen3Block, Qwen3Config, SafeTensorsBF16, AttnHalf, MlpHalf, RMSNorm


def load_embed_table(model_dir: Path) -> np.ndarray:
    st = SafeTensorsBF16(model_dir / "model.safetensors")
    for key in ("model.embed_tokens.weight", "embed_tokens.weight"):
        if key in st.hdr:
            return st.tensor(key).numpy().astype(np.float32)
    raise KeyError("embed_tokens.weight not found")


def rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    v = (x * x).mean(axis=-1, keepdims=True) + eps
    return (x / np.sqrt(v)) * w


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="dir containing config.json and model.safetensors")
    ap.add_argument("--calib-ids", required=True, help="JSON list of token-id lists for calibration texts")
    ap.add_argument("--official-ids", default=None, help="optional JSON list of 4 token-id lists for FP32 ref")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--num-calib", type=int, default=8)
    ap.add_argument("--mask-neg", type=float, default=-128.0, help="additive mask for masked positions")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model_dir = Path(args.model_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config(model_dir)
    nl, seq = cfg.nlayers, args.seq
    st = SafeTensorsBF16(model_dir / "model.safetensors")
    t0 = time.time()
    blocks = [Qwen3Block(st, cfg, i, seq).eval() for i in range(nl)]
    norm_name = "model.norm.weight" if "model.norm.weight" in st.hdr else "norm.weight"
    norm_w = st.tensor(norm_name).numpy().astype(np.float32)
    del st
    print(f"loaded {nl} layers in {time.time()-t0:.1f}s", flush=True)

    emb_table = load_embed_table(model_dir)
    cal_ids = json.loads(Path(args.calib_ids).read_text(encoding="utf-8"))[: args.num_calib]

    def make_in(ids):
        ids = ids[: seq - 1]
        pad = seq - len(ids)
        e = emb_table[np.array([0] * pad + ids, dtype=np.int64)].astype(np.float32)
        mk = np.full((seq, seq), args.mask_neg, dtype=np.float32)
        causal = np.tril(np.ones((seq, seq), dtype=bool))
        mk[pad:, pad:] = np.where(causal[pad:, pad:], 0.0, args.mask_neg)
        if pad > 0:
            mk[:pad, pad:] = 0.0
        return e, mk, pad

    H_all, H2_all, M_cal = [[] for _ in range(nl)], [[] for _ in range(nl)], []
    with torch.no_grad():
        for ids in cal_ids:
            e, mk, pad = make_in(ids)
            M_cal.append(mk)
            x = torch.from_numpy(e)[None]
            am = torch.from_numpy(mk)[None, None]
            for i, blk in enumerate(blocks):
                h = blk.ln1(x)
                H_all[i].append(h[0].numpy().astype(np.float32))
                h2_pre = x
                # compute exact x1 via attn_core for H2 without duplicating code:
                ao = blk.attn_core(h, am)
                x1 = x + ao
                h2 = blk.ln2(x1)
                H2_all[i].append(h2[0].numpy().astype(np.float32))
                x = x1 + blk.mlp_core(h2)
        print(f"calibration forward pass done in {time.time()-t0:.1f}s", flush=True)

        for i in range(nl):
            ddir = out / f"cal_l{i}"
            ddir.mkdir(exist_ok=True)
            for s_idx, mk in enumerate(M_cal):
                h_np = H_all[i][s_idx].copy()
                h2_np = H2_all[i][s_idx].copy()
                pad_rows = np.where((mk == args.mask_neg).all(axis=1))[0]
                for r in pad_rows:
                    h_np[r] = h_np[-1]
                    h2_np[r] = h2_np[-1]
                np.save(ddir / f"h_{s_idx:03d}.npy", h_np)
                np.save(ddir / f"h2_{s_idx:03d}.npy", h2_np)
                np.save(ddir / f"m_{s_idx:03d}.npy", mk)
        del H_all, H2_all

        np.savez(
            out / "ln_weights.npz",
            ln1_w=np.stack([b.ln1.weight.detach().numpy() for b in blocks]).astype(np.float32),
            ln2_w=np.stack([b.ln2.weight.detach().numpy() for b in blocks]).astype(np.float32),
            final_w=norm_w,
            eps=np.float32(cfg.eps),
        )

        # Exact per-layer sample-0 inputs for ORT verification of every exported ONNX
        e0, mk0, _ = make_in(cal_ids[0])
        exact_h, exact_h2 = [], []
        x = torch.from_numpy(e0)[None]
        am = torch.from_numpy(mk0)[None, None]
        for blk in blocks:
            exact_h.append(blk.ln1(x).numpy().astype(np.float32))
            ao = blk.attn_core(blk.ln1(x), am)
            x1 = x + ao
            exact_h2.append(blk.ln2(x1).numpy().astype(np.float32))
            x = x1 + blk.mlp_core(blk.ln2(x1))

        # Optional official 4-text FP32 reference vectors + raw inputs for board benchmark
        if args.official_ids:
            off_ids = json.loads(Path(args.official_ids).read_text(encoding="utf-8"))
            vecs = []
            for k, ids in enumerate(off_ids):
                e, mk, _ = make_in(ids)
                e.astype(np.float32).tofile(out / f"off_emb{k}.f32")
                mk.astype(np.float32).tofile(out / f"off_m{k}.f32")
                xt = torch.from_numpy(e)[None]
                amt = torch.from_numpy(mk)[None, None]
                for blk in blocks:
                    xt = blk(xt, amt)
                v = rms_norm_np(xt[0, -1].numpy(), norm_w, cfg.eps)
                vecs.append(v / np.linalg.norm(v))
            np.save(out / "official4_fp32.npy", np.array(vecs, dtype=np.float32))
            print("saved official4_fp32.npy", flush=True)

    try:
        import onnxruntime as ort
        has_ort = True
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
    except ImportError:
        has_ort = False
        print("WARNING: onnxruntime not installed, skipping ONNX pre-check", flush=True)

    for i, blk in enumerate(blocks):
        adir = out / f"onnx_a{i}"
        mdir = out / f"onnx_m{i}"
        adir.mkdir(exist_ok=True)
        mdir.mkdir(exist_ok=True)
        ah = AttnHalf(blk).eval()
        mh = MlpHalf(blk).eval()
        ap = adir / "model.onnx"
        mp = mdir / "model.onnx"
        torch.onnx.export(
            ah, (torch.randn(1, seq, blk.ln1.weight.numel()), torch.zeros(seq, seq)), str(ap),
            input_names=["h", "attn_mask"], output_names=["attn_o"], opset_version=12, use_external_data_format=True,
        )
        torch.onnx.export(
            mh, (torch.randn(1, seq, blk.ln1.weight.numel()),), str(mp),
            input_names=["h2"], output_names=["mo"], opset_version=12, use_external_data_format=True,
        )
        if has_ort:
            oa = ort.InferenceSession(str(ap), sess_options=so, providers=["CPUExecutionProvider"]).run(
                None, {"h": exact_h[i], "attn_mask": mk0}
            )[0][0]
            om = ort.InferenceSession(str(mp), sess_options=so, providers=["CPUExecutionProvider"]).run(
                None, {"h2": exact_h2[i]}
            )[0][0]
            with torch.no_grad():
                pa = ah(torch.from_numpy(exact_h[i]), torch.from_numpy(mk0)).numpy()[0]
                pm = mh(torch.from_numpy(exact_h2[i])).numpy()[0]
            ca = float(np.dot(oa.ravel(), pa.ravel()) / (np.linalg.norm(oa) * np.linalg.norm(pa) + 1e-12))
            cm = float(np.dot(om.ravel(), pm.ravel()) / (np.linalg.norm(om) * np.linalg.norm(pm) + 1e-12))
            if ca < 0.999 or cm < 0.999:
                raise RuntimeError(f"ONNX verification failed at layer {i}: attn={ca}, mlp={cm}")
        if (i + 1) % 7 == 0:
            print(f"exported & verified layers 0..{i} in {time.time()-t0:.1f}s", flush=True)

    print(f"DONE: {2*nl} half-block ONNXs in {out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
