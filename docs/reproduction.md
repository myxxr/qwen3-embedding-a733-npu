# 完整复现指南

本文档覆盖从零编译 56 个 NBG 并在香橙派 4 Pro（全志 A733）上运行 `Qwen3-Embedding-0.6B` 的全部步骤。

## 0. 硬件与版本前提

| 项目 | 实测版本 |
|---|---|
| 开发板 | Orange Pi 4 Pro（全志 A733，2×Cortex-A76 + 6×Cortex-A55，12 GB RAM） |
| NPU | VeriSilicon / Vivante `VIP9000NANODI_PLUS`（3 TOPS INT8 标称） |
| 内核 / 设备节点 | `6.6.98-sun60iw2`，`/dev/vipcore`（major 199） |
| 板端运行时 | VIPLite userspace `2.0.3.2-AW-2024-08-30`（`/usr/lib/libVIPhal.so`、`libNBGlinker.so`、头文件 `/usr/include/vip_lite.h`） |
| PC 编译工具链 | 全志官方 ACUITY `6.30.22`（镜像 `ubuntu-npu:v2.0.10.2`），目标优化参数 `VIP9000NANODI_PLUS_PID0X1000003B` |

> 注意：`seq` 在 NBG 编译后固定（本项目默认 `seq=512`）。短文本会在左侧填充到 512，单次前向的 NPU 计算量恒定。

## 1. 准备模型文件（x86 与开发板都需要）

```bash
bash scripts/fetch_model.sh /path/to/qwen3_model https://hf-mirror.com
# 直连 Hugging Face 可达时，第二个参数改为 https://huggingface.co
```

生成 `config.json`、`tokenizer.json` 和 `model.safetensors`（约 1.19 GB，BF16）。

## 2. 准备校准 token IDs

ACUITY 镜像内自带的 Python `tokenizers` 0.10.x 太旧，无法解析 Qwen3 新版 `tokenizer.json` 的 post-processor。因此**在开发板（或任意装有 `tokenizers>=0.21` 的机器）上先分词好**：

```bash
# 开发板上需 pip 安装 tokenizers（若系统包冲突可加 --user --break-system-packages --ignore-installed）
pip3 install --user tokenizers==0.22.1
python3 scripts/gen_calib_ids.py --tokenizer /path/to/qwen3_model/tokenizer.json --seq 512 --out-dir ./calib_ids_out
```

得到 `calib_ids.json`（4 条短文本 + 4 条长文本的 token IDs）和 `official4_ids.json`（官方 README 测试对）。

## 3. x86 导出 ONNX 与校准激活（无需 `transformers`）

在装有 Python 3 + `torch`（实测 `torch 1.5.1` 也可，支持到 opset 12）+ `numpy` 的环境（可直接使用 ACUITY 容器/chroot 内的 Python）执行：

```bash
# 若用 ACUITY 容器/chroot 的 Python 3.8，确认没有从外部导入不兼容语法（本脚本兼容 Python 3.8 / 3.14）
python3 convert/export_half_blocks.py \
  --model-dir /path/to/qwen3_model \
  --calib-ids calib_ids_out/calib_ids.json \
  --official-ids calib_ids_out/official4_ids.json \
  --out-dir work/exp \
  --seq 512 --num-calib 8 --threads 16
```

产出内容：
- `work/exp/onnx_a0..27/model.onnx` 和 `onnx_m0..27/model.onnx`（**各自独立目录存放外部权重**，避免文件名互相覆盖）；
- `work/exp/cal_l0..27/*.npy`（来自真实 FP32 全模型前向的 `ln1(x)`、`ln2(x1)` 激活校准集）；
- `work/exp/ln_weights.npz`（CPU 端做 FP32 RMSNorm 所需的 `ln1_w/ln2_w/final_w/eps`）；
- `work/exp/official4_fp32.npy` 与 `off_emb*.f32`（板端精度对比基准）。

若环境装有 `onnxruntime`，脚本会自动逐个用 ORT 跑前向并与 PyTorch 半块输出核对（余弦 < 0.999 直接报错中止）。

## 4. 在 ACUITY 环境并行编译 56 个 int16 NBG

### 方式 A：Docker（官方标准方式）

```bash
docker run -d --name acuity_qwen \
  -v "$PWD":/repo \
  ubuntu-npu:v2.0.10.2 sleep infinity

# 把模型目录和 calib_ids 拷进容器可见目录后，在容器内运行：
docker exec -it \
  -e ACUITY_PATH=/root/acuity-toolkit-whl-6.30.22/bin \
  -e VIV_SDK=/root/Vivante_IDE/VivanteIDE5.11.0/cmdtools \
  acuity_qwen bash -lc '
    cd /repo
    python3 convert/acuity_build.py \
      --work-dir /repo/work/exp \
      --out-dir /repo/work/nbg_out \
      --workers 6 --iterations 8
  '
```

### 方式 B：无 Docker 的 chroot（提取官方 OCI 镜像 rootfs 后）

挂载 `proc`、`/dev`、`dev/pts`、`sys` 到 rootfs 对应目录，进入 chroot 执行同样的 `acuity_build.py`（注意显式传入 `ACUITY_PATH`、`VIV_SDK` 和干净的 `PATH`）。

`acuity_build.py` 内部对每路半块自动执行：
`pegasus import onnx` → `generate inputmeta`（改为 `category: undefined`、`reverse_channel: false`）→ `quantize`（`--quantizer dynamic_fixed_point --qtype int16`）→ `export ovxlib`（`--pack-nbg-unify`）。

最终产物：`work/nbg_out/` 下共 56 个 `.nb`（每个约 14～16 MB，总计约 820 MB）加 `ln_weights.npz`。

## 5. 开发板部署

把整个 `work/nbg_out` 传到开发板（例如 `~/qwen_npu/halves28_nbg`），然后：

```bash
# 系统依赖
sudo apt-get update
sudo apt-get install -y python3-numpy python3-pip gcc
pip3 install --user --break-system-packages tokenizers==0.22.1

# 编译 VIPLite 混合运行库
cd runtime
bash build.sh

# 1) 运行精度与速度基准（包含官方 README 相似度矩阵对比）
python3 benchmark.py --model-dir ~/qwen_npu/model --nbg-dir ~/qwen_npu/halves28_nbg --seq 512

# 2) 启动 OpenAI 兼容 HTTP 服务（默认仅监听本机 127.0.0.1）
python3 serve_qwen_npu.py \
  --model-dir ~/qwen_npu/model \
  --nbg-dir ~/qwen_npu/halves28_nbg \
  --ln-npz ~/qwen_npu/halves28_nbg/ln_weights.npz \
  --port 8089
```

调用示例：

```bash
curl http://127.0.0.1:8089/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3-Embedding-0.6B", "input": ["什么是全志A733的NPU？", "Wireless earbuds review"]}'
```

Python 内调用（支持官方检索指令前缀与 MRL 维度裁剪）：

```python
from qwen_hybrid_embed import Qwen3HybridEmbedder
emb = Qwen3HybridEmbedder("~/qwen_npu/model", "~/qwen_npu/halves28_nbg", "~/qwen_npu/halves28_nbg/ln_weights.npz")
q = emb.encode("什么是全志A733？", instruct="Given a web search query, retrieve relevant passages that answer the query")
d = emb.encode("全志A733内置一颗支持INT8和INT16计算的Vivante NPU。")
v_short = emb.encode("测试文本", dims=256)  # MRL 截取前 256 维并重新归一化
```
