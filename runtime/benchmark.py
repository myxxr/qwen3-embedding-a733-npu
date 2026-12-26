#!/usr/bin/env python3
"""Accuracy & latency benchmark for the Qwen3-Embedding-0.6B NPU hybrid runtime on the board."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from qwen_hybrid_embed import Qwen3HybridEmbedder

TASK = "Given a web search query, retrieve relevant passages that answer the query"
QUERIES = ["What is the capital of China?", "Explain gravity"]
DOCS = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=str(Path.home() / "qwen_npu/model"))
    ap.add_argument("--nbg-dir", required=True)
    ap.add_argument("--ln-npz", default=None)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--loops", type=int, default=5)
    args = ap.parse_args()
    ln_npz = args.ln_npz or str(Path(args.nbg_dir) / "ln_weights.npz")

    t0 = time.time()
    emb = Qwen3HybridEmbedder(args.model_dir, args.nbg_dir, ln_npz, seq=args.seq)
    print(f"Loaded 56 NBGs in {time.time()-t0:.1f}s: {emb.info_str}")

    qv = emb.encode_batch(QUERIES, instruct=TASK)
    dv = emb.encode_batch(DOCS)
    qv = np.array(qv); dv = np.array(dv)
    sim = qv @ dv.T
    print("Official README 2x2 similarity (official reference: [[0.7646, 0.1414], [0.1355, 0.6]]):")
    print(np.round(sim, 4).tolist())

    ref_npy = Path(args.nbg_dir) / "official4_fp32.npy"
    if ref_npy.is_file():
        ref = np.load(ref_npy)
        # compute exact vectors for official order [q0, q1, d0, d1]
        vecs = np.concatenate([qv, dv], axis=0)
        cos = [float(np.dot(vecs[i], ref[i])) for i in range(4)]
        print("Per-text cosine similarity (NPU hybrid vs FP32):", [round(c, 6) for c in cos], "mean:", round(float(np.mean(cos)), 6))

    # Short-text latency
    for _ in range(2):
        emb.encode("Warmup test sentence for NPU benchmark.")
    ts = []
    for _ in range(args.loops):
        emb.encode("中国的首都是哪里？请给出简短回答并介绍相关历史文化背景。")
        ts.append(emb.stats_last)
    wall = np.mean([s["wall_s"] for s in ts])
    npu = np.mean([s["npu_s"] for s in ts])
    print(f"Single window (seq={args.seq}) end-to-end: {wall:.3f}s (pure NPU {npu:.3f}s, CPU+glue {wall-npu:.3f}s)")

    # Long text (>512 tokens) chunking test
    long_text = ("大型语言模型的语义检索依赖高质量的文本向量表示。我们需要把长文档编码成稠密向量，以便在海量知识库中快速找到相关段落。" * 40)
    v_long = emb.encode(long_text)
    st = emb.stats_last
    print(f"Long text ({len(long_text)} chars, {st['chunks']} chunks): {st['wall_s']:.3f}s total (pure NPU {st['npu_s']:.3f}s), dim={len(v_long)}, norm={np.linalg.norm(v_long):.4f}")


if __name__ == "__main__":
    main()
