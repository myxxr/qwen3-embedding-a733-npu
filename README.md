# qwen3-embedding-a733-npu

在 **香橙派 4 Pro（全志 Allwinner A733，Vivante VIP9000 NANODI+ NPU）** 上运行 **`Qwen/Qwen3-Embedding-0.6B`** 文本向量模型的实验性原型实现。

所有**矩阵乘法计算（Q/K/V/O 投影、SwiGLU gate/up/down 投影、注意力 QKᵀ 与 PV 乘法）都在 NPU 的 INT16 NN 引擎上执行**；CPU 只负责占比极小的逐元素胶水计算（FP32 残差加法、RMSNorm、int16 量化/反量化、分词、词嵌入查表与向量归一化），并通过 C 语言 OpenMP 并行压缩开销。

> 本文所有性能与精度数字均为在真实开发板上实测的结果，而非模拟估算。详细原理、踩坑记录与参数说明见 `docs/` 和配套技术文章。

## 预编译成品下载（免编译、开箱即用）

已经把 **56 个 int16 NBG 子图 + ARM64 预编译 C 运行库 + Python 客户端 / OpenAI HTTP 服务** 打成一个包放在 **[GitHub Releases](https://github.com/myxxr/qwen3-embedding-a733-npu/releases/tag/v1.0.0-prebuilt)**：

**[qwen3-embedding-0.6b-a733-npu-prebuilt.tar.gz](https://github.com/myxxr/qwen3-embedding-a733-npu/releases/download/v1.0.0-prebuilt/qwen3-embedding-0.6b-a733-npu-prebuilt.tar.gz)**（约 810MB）

在香橙派 4 Pro 上解压后直接跑（无需 ACUITY、无需 x86 编译）：

```bash
sudo apt-get install -y python3-numpy python3-pip gcc
pip3 install --user --break-system-packages tokenizers==0.22.1

tar -xzf qwen3-embedding-0.6b-a733-npu-prebuilt.tar.gz
cd qwen_npu/runtime

# 拉取分词器和权重（CPU 查词嵌入表用，支持 hf-mirror 国内加速）
mkdir -p ~/qwen_model && cd ~/qwen_model
for f in tokenizer.json model.safetensors; do
  curl -fSL -o "$f" "https://hf-mirror.com/Qwen/Qwen3-Embedding-0.6B/resolve/main/$f"
done
cd -

# 1) 一键测精度与速度
python3 benchmark.py --model-dir ~/qwen_model --nbg-dir ../halves28_nbg --ln-npz ../halves28_nbg/ln_weights.npz --seq 512 --loops 3

# 2) 启动 OpenAI 兼容 HTTP 服务（http://127.0.0.1:8089/v1/embeddings）
python3 serve_qwen_npu.py --model-dir ~/qwen_model --nbg-dir ../halves28_nbg --ln-npz ../halves28_nbg/ln_weights.npz --port 8089
```

如果换到其他系统版本 `.so` 不兼容，进入 `qwen_npu/runtime` 执行 `bash build.sh` 一秒重编。

## 实测结果（Orange Pi 4 Pro，内核 6.6.98-sun60iw2，VIPLite 2.0.3.2）

测试模型为原版 `Qwen/Qwen3-Embedding-0.6B`（28 层，hidden 1024，GQA 16Q/8KV，head_dim 128），固定序列长度 `seq=512` 编译 int16 NBG，输入统一左填充。

### 精度

| 指标 | 原版 FP32 参考 | 本 NPU 原型实测 |
|---|---|---|
| 官方 README 2×2 相似度矩阵 | `[[0.7646, 0.1414], [0.1355, 0.6000]]` | **`[[0.7638, 0.1484], [0.1466, 0.6166]]`** |
| 4 句测试向量与精确 FP32 的余弦 | 1.0000 | **0.9937 – 0.9965（均值 0.9953）** |
| 中文问答 `cos("中国的首都是哪里", "中国首都是北京")` | — | **0.827**（无关耳机文本仅 0.106） |
| 跨语言 `cos("What is the capital of China?", "中国首都是北京")` | — | **0.642** |

对比参照：若把残差流也放在单张量单尺度 int16 图里跑（单体 int16 NBG），由于 Qwen3 从第 2 层开始残差通道存在高达 ~6500 的巨激活值（massive activation），ACUITY 默认校准会把残差主干固定点位置压到 `fl=2`（步长 0.25），导致仅 4 层时余弦相似度就从单层的 0.9999 崩到 **0.78**。将残差加法与 RMSNorm 留在 CPU FP32 后问题得到解决。

### 速度与资源

| 项目 | 实测值 |
|---|---|
| NBG 文件数量 / 总大小 | 56 个半块 NBG（每层 Attention 半块 + MLP 半块），合计 **815.8 MB** |
| 板端首次加载 + prepare | 约 **5.7s**（页缓存热）/ **23s**（冷加载） |
| 512-token 单窗口端到端 | **9.1 – 10.0 s/条**（纯 NPU 8.3–9.6s，C 端 CPU 胶水约 0.38s） |
| NPU 矩阵引擎时钟 / 板温 | 852 MHz / 34–36°C（无过热降频） |
| HTTP 批量编码 4 条文本 | **约 40.7 s**（单 NPU 串行处理） |
| 2320 字长文本（约 4 个重叠窗口） | **约 36.5 – 40 s** |
| x86 并行编译 56 个 NBG | **6 分 57 秒**（40 核主机，6 路并行 ACUITY 6.30.22） |

## 工作原理

```text
text ──► tokenizers 分词 + BF16 嵌入表查表(memmap) ──► 左填充到 seq=512 的 emb 向量
                                                        │
                     ┌──────────────────────────────────┘
                     ▼   (循环 28 层，全部在板端 C 库中调度)
        ┌─ CPU FP32: RMSNorm(ln1) + int16 量化 ─► NPU: Attention 半块 (QKV, q/k_norm, RoPE, softmax, O) ─► ao
        │     CPU FP32: x1 = x + ao
        └─ CPU FP32: RMSNorm(ln2) + int16 量化 ─► NPU: MLP 半块 (gate/up/down SwiGLU) ────────────────► mo
                  CPU FP32: x = x1 + mo
                     │
                     ▼ 最后一行 (row seq-1) + final RMSNorm + L2 归一化
              1024 维句向量（支持指令前缀、MRL 维度裁剪、>512 tokens 分块池化）
```

- **为什么不用 FP32 上 NPU**：VIP9000 的 FP32 层会落到 PPU 软件着色器路径，公开实测同芯片 300M EmbeddingGemma FP32 NBG 每条文本要 19–23 秒，0.6B 的 Qwen 预计要 1–2 分钟；int16 (`dynamic_fixed_point`) 才能稳定调用真正的 NN 矩阵引擎（`nn table size` 远大于 `ppu instr size`）。
- **为什么不使用 int16 默认残差量化**：上述巨激活离群通道动态范围问题。
- **为什么拆成每层 2 个半块**：① 把残差流跨层传递留在 CPU FP32，消除主干量化误差；② 每个半块 NBG 只有约 15MB，适合 x86 多核高并发并行编译（比单体 841MB NBG 串行 `gen_nbg` 快一个数量级）；③ 校准集可直接采集真实 FP32 下各层的 `ln1(x)` / `ln2(x1)` 分布。

## 目录结构

```text
convert/
  qwen3_graph.py           # 纯 torch 实现的 Qwen3 Block 与半块（直接读 BF16 safetensors，无需 transformers）
  export_half_blocks.py    # 采集 28 层 FP32 校准激活、导出 56 个独立目录 ONNX 并用 onnxruntime 校验
  acuity_build.py          # ACUITY pegasus 并行编译脚本（import -> inputmeta -> int16 quantize -> NBG）
runtime/                   # 开发板端运行代码
  qwen_hybrid_rt.c         # VIPLite C 运行库（加载 56 个 NBG，OpenMP 多线程跑残差/RMSNorm/int16 转换）
  build.sh                 # gcc 编译生成 libqwen_hybrid_rt.so
  qwen_hybrid_embed.py     # Python 客户端（memmap 嵌入表、分块、指令前缀、MRL 维度裁剪、线程安全锁）
  serve_qwen_npu.py        # OpenAI 兼容 HTTP 服务（POST /v1/embeddings，GET /v1/models，/health）
  benchmark.py             # 精度与延迟基准测试
  systemd/                 # systemd 服务模板
scripts/
  fetch_model.sh           # 从 hf-mirror 或 HuggingFace 下载模型权重与分词器
  gen_calib_ids.py         # 生成校准用 token IDs（兼容容器内旧版 tokenizers）
docs/
  reproduction.md          # 从零复现完整指南
```

## 已知限制（诚实说明）

1. **固定窗口长度**：NBG 形状固定为 `seq=512`（编译时指定）。短文本左侧填充到 512 也要花满一个窗口的时间（约 9–10 秒），不会因为是短句就变快。如需更高吞吐的短句场景，可用 `--seq 128` 重新导出编译一套 NBG。
2. **超长文本为分块近似**：Qwen3-Embedding 原生支持 32K 全局上下文，本原型对超过 511 tokens 的输入按窗口切分（默认重叠 32 tokens）分别编码后对句向量取均值。分块间没有跨窗口全局注意力，属于近似方案。
3. **并发串行**：板子只有 1 颗 NPU，Python 客户端内置互斥锁串行化请求，多客户端 HTTP 并发请求会排队执行。
4. **平台绑定**：NBG 针对 `VIP9000NANODI_PLUS_PID0X1000003B`（A733/T736）与 VIPLite `2.0.3.2` 编译，不能直接在 RK3588 或昇腾等其他 NPU 上使用。

## 许可

本项目代码采用 MIT License（见 `LICENSE`）。模型权重归 Qwen 团队所有（Apache-2.0），全志 ACUITY / Vivante 工具链遵循其各自商业/专有许可，均不包含在本仓库内。
