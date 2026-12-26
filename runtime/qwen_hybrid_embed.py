"""Qwen3-Embedding-0.6B hybrid NPU embedder (transformer linear layers on A733 NPU, FP32 glue on CPU)."""
from __future__ import annotations

import ctypes
import json
import struct
import threading
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

EOS_ID = 151643  # <|endoftext|> (also added automatically by tokenizer post-processor)


class Qwen3HybridEmbedder:
    def __init__(
        self,
        model_dir: str | Path,
        nbg_dir: str | Path,
        ln_npz: str | Path,
        so_path: str | Path | None = None,
        *,
        seq: int = 512,
        nl: int = 28,
    ):
        self.model_dir = Path(model_dir)
        self.nbg_dir = Path(nbg_dir)
        self.seq = seq
        self.nl = nl
        so = Path(so_path) if so_path else Path(__file__).resolve().parent / "libqwen_hybrid_rt.so"
        self.lib = ctypes.CDLL(str(so))
        self.lib.qh_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.qh_load.restype = ctypes.c_void_p
        self.lib.qh_set_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float
        ]
        self.lib.qh_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.lib.qh_last_npu_ms.argtypes = [ctypes.c_void_p]
        self.lib.qh_last_npu_ms.restype = ctypes.c_double

        w = np.load(str(ln_npz))
        self._w_keep = [
            np.ascontiguousarray(w["ln1_w"], dtype=np.float32),
            np.ascontiguousarray(w["ln2_w"], dtype=np.float32),
            np.ascontiguousarray(w["final_w"], dtype=np.float32),
        ]
        eps = float(w["eps"])
        info = ctypes.create_string_buffer(512)
        self.ctx = self.lib.qh_load(str(self.nbg_dir).encode(), nl, seq, info, 512)
        if not self.ctx:
            raise RuntimeError("qh_load failed: " + info.value.decode(errors="ignore"))
        self.info_str = info.value.decode()
        ptrs = [ctypes.cast(a.ctypes.data, ctypes.c_void_p) for a in self._w_keep]
        self.lib.qh_set_weights(self.ctx, ptrs[0], ptrs[1], ptrs[2], ctypes.c_float(eps))
        self._out_buf = np.zeros(1024, dtype=np.float32)
        self._out_ptr = self._out_buf.ctypes.data_as(ctypes.c_void_p)

        tok_path = str(self.model_dir / "tokenizer.json")
        self.tok_full = Tokenizer.from_file(tok_path)
        self.tok_trunc = Tokenizer.from_file(tok_path)
        self.tok_trunc.enable_truncation(max_length=seq - 1)

        self._load_word_table()
        self.stats_last = {"chunks": 0, "wall_s": 0.0, "npu_s": 0.0}
        self._lock = threading.Lock()

    def _load_word_table(self):
        st = self.model_dir / "model.safetensors"
        with open(st, "rb") as f:
            (hl,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hl))
        m = hdr["embed_tokens.weight"]
        off = 8 + hl + m["data_offsets"][0]
        self._word_u16 = np.memmap(st, dtype="<u2", mode="r", offset=off, shape=tuple(m["shape"]))

    def _embed_rows(self, ids: list[int]) -> np.ndarray:
        u = np.asarray(self._word_u16[np.asarray(ids, dtype=np.int64)], dtype=np.uint32) << 16
        return u.view(np.float32)

    def _run_window(self, ids: list[int]) -> np.ndarray:
        ids = ids[: self.seq - 1]
        pad = self.seq - len(ids)
        full_ids = [0] * pad + ids
        emb = np.ascontiguousarray(self._embed_rows(full_ids), dtype=np.float32)
        with self._lock:
            rc = self.lib.qh_forward(
                self.ctx, emb.ctypes.data_as(ctypes.c_void_p), int(pad), self._out_ptr
            )
            npu_s = self.lib.qh_last_npu_ms(self.ctx) / 1000.0
        if rc != 0:
            raise RuntimeError(f"qh_forward failed with code {rc}")
        return self._out_buf.copy(), npu_s

    def encode_vec(self, text: str, instruct: str | None = None, dims: int = 1024, overlap: int = 32) -> np.ndarray:
        t0 = time.perf_counter()
        if instruct:
            text = f"Instruct: {instruct}\nQuery:{text}"
        raw_ids = self.tok_full.encode(text).ids
        # strip trailing EOS so chunk builder can append exactly one EOS per window
        body = list(raw_ids[:-1]) if raw_ids and raw_ids[-1] == EOS_ID else list(raw_ids)
        max_body = self.seq - 1
        if len(body) <= max_body:
            ids = body + [EOS_ID]
            h, npu_s = self._run_window(ids)
            chunks = 1
        else:
            stride = max(1, max_body - overlap)
            pieces = []
            start = 0
            while start < len(body):
                seg = body[start : start + max_body]
                pieces.append(seg + [EOS_ID])
                if start + max_body >= len(body):
                    break
                start += stride
            vecs = []
            npu_s = 0.0
            for ids in pieces:
                h, ns = self._run_window(ids)
                vecs.append(h)
                npu_s += ns
            h = np.mean(np.stack(vecs, axis=0), axis=0)
            chunks = len(pieces)

        v = h[:dims].copy() if dims < 1024 else h
        v = v / (float(np.linalg.norm(v)) or 1.0)
        self.stats_last = {
            "chunks": chunks,
            "wall_s": time.perf_counter() - t0,
            "npu_s": npu_s,
        }
        return v

    def encode(self, text: str, instruct: str | None = None, dims: int = 1024) -> list[float]:
        return self.encode_vec(text, instruct=instruct, dims=dims).tolist()

    def encode_batch(self, texts: list[str], instruct: str | None = None, dims: int = 1024) -> list[list[float]]:
        return [self.encode(t, instruct=instruct, dims=dims) for t in texts]
