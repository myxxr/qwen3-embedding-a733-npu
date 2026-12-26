#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for Qwen3-Embedding-0.6B on A733 NPU.

Usage:
  python3 serve_qwen_npu.py --nbg-dir ~/qwen_npu/halves28_nbg --ln-npz ~/qwen_npu/ln_weights.npz --port 8089
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qwen_hybrid_embed import Qwen3HybridEmbedder

MODEL_ID = "Qwen3-Embedding-0.6B-a733-npu-hybrid"
MAX_BODY = 8 << 20
MAX_INPUTS = 64


def make_handler(embedder, default_instruct):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            print("[http] " + (fmt % args), flush=True)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local-npu"}]})
            elif self.path.rstrip("/") == "/health":
                self._send(200, {"status": "ok", "backend": embedder.info_str})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/embeddings":
                return self._send(404, {"error": {"message": "not found"}})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0 or n > MAX_BODY:
                    return self._send(413, {"error": {"message": "invalid body size"}})
                req = json.loads(self.rfile.read(n))
                inp = req.get("input")
                texts = [inp] if isinstance(inp, str) else inp
                if not isinstance(texts, list) or not texts or len(texts) > MAX_INPUTS or not all(isinstance(t, str) for t in texts):
                    return self._send(400, {"error": {"message": f"'input' must be string or list of 1..{MAX_INPUTS} strings"}})
                dims = int(req.get("dimensions", 1024))
                dims = max(32, min(1024, dims))
                instruct = req.get("instruction", default_instruct)
                t0 = time.time()
                vecs = embedder.encode_batch(texts, instruct=instruct, dims=dims)
                dt = time.time() - t0
                total_chars = sum(len(t) for t in texts)
                self._send(200, {
                    "object": "list",
                    "model": req.get("model") or MODEL_ID,
                    "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
                    "usage": {"prompt_tokens": total_chars // 3, "total_tokens": total_chars // 3},
                    "timing": {"seconds": round(dt, 3)},
                })
            except Exception as e:
                self._send(500, {"error": {"message": str(e)}})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/myxxr/qwen_npu/model")
    ap.add_argument("--nbg-dir", required=True)
    ap.add_argument("--ln-npz", default=None, help="defaults to <nbg-dir>/ln_weights.npz")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--instruct", default=None, help="default task instruction for query strings")
    args = ap.parse_args()
    t0 = time.time()
    ln_npz = args.ln_npz or (args.nbg_dir.rstrip("/") + "/ln_weights.npz")
    emb = Qwen3HybridEmbedder(args.model_dir, args.nbg_dir, ln_npz, seq=args.seq)
    print(f"loaded 28 layers (56 NBGs) in {time.time()-t0:.1f}s: {emb.info_str}", flush=True)
    print(f"serving on http://{args.host}:{args.port}/v1/embeddings", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(emb, args.instruct)).serve_forever()


if __name__ == "__main__":
    main()
