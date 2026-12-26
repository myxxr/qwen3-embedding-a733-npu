#!/usr/bin/env python3
"""Tokenize calibration texts (and the official README test texts) using tokenizers>=0.21.

Run on any machine with `pip install 'tokenizers>=0.21'` and Qwen3 `tokenizer.json` downloaded.
Outputs:
  calib_ids.json    - list of token-id lists (mix of short multilingual + ~512-token long texts)
  official4_ids.json- official Qwen3-Embedding README example (2 queries w/ instruct + 2 documents)

Tip: If you run export_half_blocks.py inside an old ACUITY chroot whose `tokenizers` is 0.10.x
(cannot parse Qwen3's post-processor), run this script on the board (or a modern venv) and copy
the two JSON files over.
"""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

SHORT_TEXTS = [
    "人工智能和神经网络正在改变自然语言处理的方式。大语言模型可以理解和生成多种语言，为信息检索和语义搜索提供强大的文本向量表示。",
    "The quick brown fox jumps over the lazy dog. Sentence embeddings map text into a dense vector space where semantically similar passages lie close together.",
    "In computer science, a binary search tree is a rooted binary tree data structure whose internal nodes each store a key greater than all the keys in the node's left subtree.",
    "量子计算利用量子比特的叠加态和纠缠特性，在特定计算问题上展现出超越经典计算机的潜力，例如大数分解和无序数据库搜索。",
    "Machine learning models require careful calibration when quantized to low-precision integer formats, especially large language models with heavy-tailed activation distributions.",
    "上海是中国最大的城市之一，也是重要的金融、贸易和航运中心。许多跨国企业在上海设立地区总部，推动科技创新与经济发展。",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    return quicksort(left) + pivot\n",
    "Climate change and global warming affect sea levels, weather patterns, agriculture, and biodiversity across the planet. Renewable energy sources like solar and wind power help reduce carbon emissions.",
]

PARA = (
    "Large language models rely on transformer blocks with self-attention, rotary position embeddings, RMSNorm, and gated activation functions. "
    "Quantization converts floating point weights and activations into integers to run efficiently on neural processing units. "
    "然而，在实际部署中，激活张量常常出现极端离群值，导致统一的整数量化比例损失有效精度，因此需要仔细校准固定点位置。 "
)

DEFAULT_TASK = "Given a web search query, retrieve relevant passages that answer the query"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|endoftext|>") or 151643
    tok.enable_truncation(max_length=args.seq - 1)

    calib = [tok.encode(s).ids for s in SHORT_TEXTS[:4]]
    # 4 long texts (~seq-1 tokens) to cover long-context RoPE and attention distributions
    for k in range(4):
        text = SHORT_TEXTS[k] + " " + PARA * 6
        ids = tok.encode(text).ids[: args.seq - 2] + [eos]
        calib.append(ids)

    def gdi(q):
        return f"Instruct: {DEFAULT_TASK}\nQuery:{q}"

    official = [
        tok.encode(gdi("What is the capital of China?")).ids,
        tok.encode(gdi("Explain gravity")).ids,
        tok.encode("The capital of China is Beijing.").ids,
        tok.encode("Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.").ids,
    ]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calib_ids.json").write_text(json.dumps(calib))
    (out / "official4_ids.json").write_text(json.dumps(official))
    print("wrote calib_ids.json lens:", [len(x) for x in calib])
    print("wrote official4_ids.json lens:", [len(x) for x in official])


if __name__ == "__main__":
    main()
