#!/usr/bin/env bash
# Download Qwen3-Embedding-0.6B tokenizer and model weights (model.safetensors) to a local directory.
# Usage: bash fetch_model.sh [dest_dir] [mirror_base]
#   default mirror: https://hf-mirror.com (set to https://huggingface.co if direct HF works)
set -euo pipefail
dest=${1:-"$HOME/.cache/qwen3-npu/model"}
mirror=${2:-"https://hf-mirror.com"}
base="$mirror/Qwen/Qwen3-Embedding-0.6B/resolve/main"
mkdir -p "$dest"
for f in config.json tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
  echo "fetching $f"
  curl -fSL --retry 3 -o "$dest/$f" "$base/$f"
done
if [ ! -s "$dest/model.safetensors" ]; then
  echo "fetching model.safetensors (~1.19 GB)"
  curl -fSL --retry 3 -o "$dest/model.safetensors" "$base/model.safetensors"
fi
ls -lh "$dest"
