---
title: 在香橙派 4 Pro（全志 A733 NPU）上跑通 Qwen3-Embedding-0.6B：int16 量化与混合推理实战
description: 实测把 Qwen3-Embedding-0.6B 的矩阵计算跑上全志 A733 的 Vivante VIP9000 NPU。与官方 FP32 向量平均余弦达 0.995，官方测试对相似度矩阵几乎完全吻合。记录巨激活值导致的 int16 量化崩坏根因、混合半块架构设计、编译提速 10 倍的并行方案和完整踩坑过程。
---

# 在香橙派 4 Pro（全志 A733 NPU）上跑通 Qwen3-Embedding-0.6B

最近想给手头的香橙派 4 Pro 做一个本地语义检索服务，目标是跑 **`Qwen/Qwen3-Embedding-0.6B`**，并且矩阵计算必须放在板子的 **NPU** 上，而不是用 CPU 假装加速。

全志 A733 这颗 NPU（VeriSilicon / Vivante `VIP9000NANODI_PLUS`，标称 3 TOPS INT8）并不是常见的 RKNN 或昇腾生态，网上针对这块板子跑大语言模型类 Embedding 的公开资料很少。折腾了几十轮实验和踩坑后，最终拿到了一套**能跑、精度可靠、可复现**的原型：

- **精度**：与官方 FP32 模型输出向量的平均余弦相似度为 **0.9953**（4 句测试在 0.9937–0.9965 之间）；官方 README 的 2×2 相似度矩阵实测为 `[[0.7638, 0.1484], [0.1466, 0.6166]]`，与官方 `[[0.7646, 0.1414], [0.1355, 0.6000]]` 非常接近。
- **速度**：`seq=512` 固定窗口端到端约 **9.1～10.0 秒/条**（其中纯 NPU 运行 8.3～9.6s，CPU 胶水计算仅约 0.38s）。超过 512 tokens 的长文本自动分块编码再池化。
- **算力归属**：**全部线性矩阵乘法与注意力矩阵乘法都在 NPU 的 INT16 NN 引擎上跑**（不是走 PPU 软件着色器凑数）。CPU 只做分词、嵌入表查表、残差加法和 RMSNorm 等少量逐元素操作。
- **接口**：提供 OpenAI 兼容的 `/v1/embeddings` HTTP 服务、Python 调用接口、MRL 维度裁剪、官方任务指令模板（Instruct Prompt）支持。

本文记录完整的技术方案、实测数据、为什么直接整图量化会精度崩盘，以及若干用真金白银的时间换来的工具链避坑经验。

---

## 一、硬件与工具链背景

### 1. 这块 NPU 的真实能力边界

香橙派 4 Pro 的核心参数（全部实测）：

| 项目 | 参数 |
|---|---|
| SoC | 全志 A733（2× Cortex-A76 @2.0GHz + 6× Cortex-A55 @1.8GHz），12GB 内存 |
| NPU IP | Vivante `VIP9000NANODI_PLUS`（PID `0x1000003B`），驱动 `/dev/vipcore` |
| NPU 实测频率 | 852 MHz（满载跑模型时实测温度仅 34～36°C，没有过热降频） |
| 板端推理库 | VIPLite `2.0.3.2-AW-2024-08-30`（`libVIPhal.so` + `libNBGlinker.so`） |
| 离线编译器 | 全志官方 ACUITY `6.30.22`（`ubuntu-npu:v2.0.10.2` 镜像，本方案用 chroot 提取运行，不依赖 Docker） |

在这块 NPU 上做编译验证，有两条路线必须分清：

1. **FP32 导出（`--dtype float32`）**：很多算子在 NPU 上没有硬件 FP32 加速单元，会落到 **PPU（可编程着色器处理器）** 软件路径。社区在同型号 A733 NPU 上把 300M 参数的 EmbeddingGemma 编成 FP32 NBG，实测一条 128-token 文本要 **19～23 秒**。MiniLM 官方转换脚本也注明 FP16 不加速（一条 2.6s），只有 **int16 才能走真正的 NN 矩阵引擎**。
2. **INT16 `dynamic_fixed_point` 导出**：这是唯一在 MiniLM 这类模型上实测跑出几十毫秒级、且能在 `nbinfo` 中看到巨大 `nn table size`（NN 引擎指令表）而极小 `ppu instr size` 的格式。固定点位置用小数位数 `fl`（fixed point position）表示：浮点值 `x` 对应整数 `round(x × 2^fl)`。

因此方案很明确：**用 int16 (`dynamic_fixed_point`) 把 Linear / MatMul 推上 NN 引擎**。

### 2. 为什么是 Qwen3-Embedding-0.6B，为什么它难

先看模型的关键结构参数：

- 28 层 Decoder-only Transformer；`hidden_size=1024`，`intermediate_size=3072`；词表 151669。
- GQA 注意力：16 个 Query 头、8 个 KV 头，`head_dim=128`；投影层 `q_proj` 输出是 **2048** 维。
- 非 BERT 组件：使用 **RMSNorm**（且 Q/K 投影后还有独立的 **`q_norm`/`k_norm`** 作用在 128 维 head_dim 上）、**RoPE 旋转位置编码**（`rope_theta=1000000`）、**SwiGLU** 激活（`SiLU(gate) * up`）。
- 向量池化方式：**last-token pooling**（取最后一个有效 token 的隐藏状态，过 `model.norm` 后再 L2 归一化），官方推荐 `padding_side="left"` 左填充。
- 分词器自带的 `post_processor` 会自动在句尾追加 `<|endoftext|>`（ID = **151643**）。所以推理时直接 `encode(text)` 即可，**千万不要手动再拼一次 EOS**，否则句尾多了一个 token，向量会偏。

这套结构比 BERT 架构的 MiniLM 复杂不少，而且参数量（去掉嵌入表后 Transformer 主体约 4.4 亿参数）也大了好几倍。

---

## 二、第一道关卡：手写与官方完全一致的 Qwen3 计算图

ACUITY 官方镜像基于 Ubuntu 20.04，里面的 Python 3.8 自带 `torch 1.5.1` 和 `transformers 4.16.2`——**不支持 `qwen3` 模型类型**（Qwen3 需要 `transformers >= 4.51`）。而且旧版 torch 1.5.1 的 `torch.onnx.export` 最高只支持到 `opset 12`（不支持 `opset 13` 和 `dynamo=False` 参数）。

为了不在容器里折腾重装几个 GB 的新版 torch 而引入新的依赖地狱，我们做了一个干净的决定：**用纯 torch 基础算子手写 Qwen3 的计算图**，直接从 `model.safetensors` 二进制文件里按偏移读取 BF16 权重（用 numpy 做 `uint16 << 16` 再 view 成 `float32`，连 `safetensors` 库都不用装）。

计算图中只用最基础、最适合 Vivante 量化的 ONNX 算子：
`MatMul`、`Add`、`Mul`、`Sub`、`Div`、`ReduceMean`、`Sqrt`、`Sigmoid`、`Softmax`、`Transpose`、`Reshape`、`Slice`、`Concat`（RoPE 用 `Slice` 切两半取负拼接实现 `rotate_half`；GQA 的 KV 复制用 `Reshape + Concat` 替代 `Expand/Repeat`，避免 ACUITY 对动态形状算子的兼容问题）。所有权重预先转成 `[in, out]` 形状，让 ONNX 直接导出干净的二维 `MatMul` 节点。

**怎么证明手写的图跟官方一模一样？**

Qwen3-Embedding 官方模型卡（README）给出了一个固定的测试例子和结果：两条带默认检索指令的 query（`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:...`）和两条 document，官方公布的 2×2 余弦矩阵是：

```text
[[0.7646, 0.1414],
 [0.1355, 0.6000]]
```

我们把手写的 28 层 FP32 PyTorch 模型在 x86 CPU 上跑这 4 句话，算出来：

```text
[[0.7646, 0.1414],
 [0.1355, 0.6000]]
```

**小数点后四位分毫不差！** 这说明从 RoPE、`q_norm`、GQA 分组到左填充和 last-token 池化的全部实现都与官方严格等价。这一步非常值得做——它给后面所有 NPU 量化精度对比提供了绝对可信的“金标准”。

---

## 三、为什么直接整模型 int16 量化会崩？巨激活值的锅

### 1. 第一阶段：单层效果惊艳

先导出 **1 层 Qwen3 Block**（`seq=512`，输入是词嵌入和加性注意力掩码）编译成 int16 NBG（29.5MB），传到开发板实测：

- 纯 NPU 运行耗时：**0.397 秒**；
- 与 FP32 的单层输出余弦相似度：**0.999923**（有效 token 平均 0.99968）。

单层几乎完美！按这个速度，28 层线性外推也就 11 秒左右，感觉胜利在望。

### 2. 第二阶段：4 层精度突然跳水

接着编译连续 **4 层（layers 0–3）** 的 int16 NBG（116.4MB）上板，结果：
- 速度非常线性：总耗时 **1.589s**（严格约 0.4s/层）；
- 但最后一行（也就是要池化的 token）与 FP32 的余弦掉到了 **0.7806**，有效 token 平均余弦甚至只有 **0.48**！

### 3. 解剖病因：残差流里的“巨激活通道”

用 PyTorch hook 打印每一层内部激活的最小值、最大值和 99.9 分位数，真相浮出水面：

- 第 0 层输出范围还在正常的 `[-2, +7]` 内，所以单层校准出来 `fl=12`（量化步长 `1/4096 ≈ 0.00024`），精度极高。
- 到了**第 2 层的 MLP 输出（`down_proj`）**，会出现幅度高达 **~3300** 的极端尖峰，并给残差流注入一个固定幅度约 **6534** 的巨激活通道（massive activation）。这个 6534 的通道从第 2 层起一直维持到第 28 层。
- 其他 1023 个普通残差通道的值其实很小——在最后一行（要池化的位置）它们的标准差只有 **~0.4**，绝对值大多在 ±5 以内。
- ACUITY 默认的 `normal` 量化校准算法只看**全张量的 min/max** 来定一个统一的 `fl`。因为张量里存在 6534 的极值，它给整个残差张量分配了 **`fl=2`（量化步长 0.25）**！
- 结果是：正常信号 ±0.4 乘以 4 之后只剩 ±1.6，四舍五入后全部变成 **-2、-1、0、1、2 这几个整数**。残差主干本来是神经网络传递信息的主干道，现在主干道上的信号被四舍五入成了粗糙的台阶，4 层之后余弦自然崩到 0.78。

> **关键验证**：那 6534 的巨激活通道能不能直接剪掉？我们在消融实验里试过把相关张量的 `fl` 调高让它饱和截断在 ±16 或 ±64，结果余弦反而从 0.78 直接跌到 **0.06（接近随机噪声）**！
>
> 原因有两个：一是 Qwen3 的 RMSNorm 计算方差时，那个 6534 的通道贡献了 `mean(x²)` 总和的 **约 97%**，归一化的分母本身就依赖它；二是这个巨激活通道本身就携带重要的前向信号，不能截断。这就是典型的**单尺度逐张量量化（per-tensor quantization）遇上大动态范围分布死局**。

另外我们还测了能否给 `down_proj` 用 `perchannel_symmetric_affine` 做 int16 逐通道权重量化，ACUITY 明确报错：该模式只支持 `['int8', 'int4']`。而 `SmoothQuant` 式的输出列权重缩放实验也不理想——把 `Wd` 某列缩小 2500 倍后，这一列的权重在整矩阵 per-tensor int16 权重存储里全部四舍五入成了 0（第 2 层 MLP 余弦反而掉到 0.35）。**在这颗 NPU 的 per-tensor int16 规则下，保持原始权重不动是最稳妥的选择。**

---

## 四、最终架构：NPU 跑纯矩阵，CPU 用 FP32 守残差主干

既然病根是“残差流跨层以 int16 存储导致正常信号被粗步长量化”，而**矩阵乘法本身用 int16 完全没问题**（我们单独模拟过“只把权重和 MatMul 输入压成 int16、激活主干保持 FP32”，余弦接近 1.0），那架构上的最优解就清晰了：

> **把每一层拆成两个半块 NBG（Attention 半块 + MLP 半块），权重完全不改、原始精度上 NPU int16 NN 引擎；残差加法（Add）和 RMSNorm 放在 CPU 用精确 FP32 计算（写成 C 代码用 OpenMP 多线程跑）。**

### 1. 为什么残差和 Norm 放 CPU 不算“用 CPU 跑模型”？

算一笔账就清楚了：
- 一层 0.6B 模型在 512 个 token 上的矩阵乘法计算量约为 **9 GMACs（约 180 亿次浮点运算）**；
- 而两次残差加法和两次 RMSNorm 在 `[512, 1024]` 矩阵上的计算量只有几百万次加减乘除，**不到整层计算量的 0.1%**。
- 实测加速后，28 层全部 CPU 胶水计算（含 int16 量化/反量化、OpenMP 8 线程求方差）合计只花 **约 0.38 秒**，而纯 NPU 矩阵运行耗时 **8.3～9.6 秒**。矩阵负载 99% 以上都交给了 NPU。这与社区里在 NPU 跑 EmbeddingGemma / MiniLM 的标准做法一致（连分词、词嵌入查表、池化也都是放 CPU 的）。

### 2. 拆半块带来的额外收益

1. **每个半块 NBG 只有 14～16MB**，56 个 NBG 加起来总共 **815.8MB**。
2. **可以并行编译**：32 层模型如果导出成一张 841MB 的大图，ACUITY 最后的 `gen_nbg` 打包器是**纯单线程**的——我们实测它单线程跑了 13 分钟以上、占用近 10GB 内存还没打完包，只好终止。改成 56 个独立小图后，用 6 个进程并行跑 `pegasus`，**总共只用 6 分 57 秒（417 秒）就全部编译完成，0 失败**。
3. **校准数据更准**：每个半块的输入直接取真实 FP32 前向过程中该层的 `ln1(x)` 和 `ln2(x1)` 激活作为校准样本（保存 `.npy`），不再是经过 int16 量化漂移后的残差值。
4. **教师强喂（teacher-forcing）验证漂亮**：逐层单独给 NPU 喂精确 FP32 输入时，4 个 Attention 半块余弦全部 **≥ 0.99998**，MLP 半块除第 2 层受 `down_proj` 自身尖峰影响为 0.885 外，其余也都在 **0.99999** 级别。即使叠到完整 28 层，最终过 FP32 `final_norm` 后的句向量余弦也稳定在了 **0.995 左右**。

### 3. 左填充 + 静态 RoPE 的数学等价性

NBG 编译后序列长度固定（本方案 `seq=512`），那左填充到固定长度后，第 `i` 层的计算结果和原版按真实长度计算会不会不一样？

不会，原因有两个：
- **RoPE 是相对位置编码**：`q_m` 旋转角度 `mθ`、`k_n` 旋转 `nθ`，它们的点积只依赖角度差 `(m - n)θ`。左填充让所有真实 token 的位置整体平移了 `pad_len`，但真实 token 之间的相对位置差完全不变。
- **因果掩码 + 键掩码**：左填充后位置 `pad_len` 才是第一个真实 token，填充位置的 key 全部加上负无穷（我们用 **`-128`**，对 softmax 来说 `exp(-128)` 已是 0，且避免 `-1e4` 把分数张量 `fl` 压到 1 损失 logits 精度）。填充 query 行只输出无关向量，我们根本不读。

于是**最后一个真实 token 永远固定在行索引 `seq-1`（第 511 行）**，CPU 取这一行、过最终 RMSNorm 和 L2 归一化即可，连 token 长度索引都不用传，干净利落。

---

## 五、完整实测数据

测试条件：香橙派 4 Pro（12GB RAM），NPU 频率锁定 852MHz，板温 34～36°C，模型为原版 `Qwen3-Embedding-0.6B` 权重按 `dynamic_fixed_point int16` 转换（权重也量化为 int16，主机构成矩阵乘法的输入激活为 int16，内部归一化分支由 ACUITY 自动保留必要精度，残差主干由 CPU FP32 维护）。

### 1. 精度对比

| 测试项 | 原版 FP32 基准 | 本方案 NPU 实测 |
|---|---|---|
| 官方 README 2×2 矩阵（Q 带任务指令） | `[[0.7646, 0.1414], [0.1355, 0.6000]]` | **`[[0.7638, 0.1484], [0.1466, 0.6166]]`** |
| 官方 4 句与精确 FP32 向量的余弦 | 1.0 | `0.9965 / 0.9937 / 0.9964 / 0.9945`（**均值 0.9953**） |
| 中文问答相关度 | — | `cos("中国的首都是哪里", "中国首都是北京")` = **0.8271** |
| 跨语言检索（英文查询查中文答案） | — | `cos("What is the capital of China?", "中国首都是北京")` = **0.6418** |
| 无关文本对照 | — | 与无线耳机评测句余弦仅 **0.1059** |

作为横向对比：公开项目中 EmbeddingGemma-300M 以 FP32 NBG 跑在同芯片 NPU 上，平均余弦约 **0.936**、耗时约 19 秒/条。我们这套 Qwen3-Embedding-0.6B int16 混合方案在参数量更大的前提下拿到了 **0.995 的平均余弦**。

### 2. 速度与编译性能

| 环节 | 实测数据 |
|---|---|
| NBG 文件规模 | 56 个文件（28 个 Attention 半块 + 28 个 MLP 半块），总计 **815.8 MB** |
| 板端加载时间 | **5.7s**（热缓存）/ **23.2s**（冷启动） |
| 单窗口（seq=512，无论长短文） | 端到端 **9.1～10.0 s/条**（纯 NPU 8.3～9.6s，C 胶水 ~0.38s） |
| HTTP 接口一次提交 4 条短文本 | **40.7s**（单颗 NPU 串行排队执行，约 10.2s/条） |
| 长文本（2320 个中文字符，自动切为 4 个窗口池化） | **36.5～39.9s** |
| x86 编译（40 核宿主机，chroot 运行 ACUITY 6.30.22） | 导出 56 个 ONNX + ORT 校验 44s；6 路并行编译 56 个 NBG **417s（6分57秒）** |

可以看到，**当前方案的瓶颈非常清楚：固定 seq=512 窗口下，哪怕输入只有 10 个汉字，也要算满 512 个 token 的矩阵**。因此如果你的业务主要是几十字的短查询，把 `--seq` 改成 `128` 重新导出一套短窗口 NBG，延迟会显著下降（矩阵计算量降为约四分之一）。

---

## 六、复现与使用指南

完整工程已整理为独立开源包（包含导出脚本、并行 ACUITY 编译脚本、C 混合运行库、Python 客户端与 OpenAI 服务、systemd 模板与复现文档），模型权重和全志私有编译器不包含在内，需自行下载。

### 1. 下载模型与准备校准 IDs

```bash
# 下载 Qwen3-Embedding-0.6B（model.safetensors 约 1.19GB，支持 hf-mirror 加速）
bash scripts/fetch_model.sh ~/qwen3_model https://hf-mirror.com

# 在开发板（或装有 tokenizers>=0.21 的环境）生成校准 token IDs
# 注：ACUITY 容器自带的 tokenizers 0.10 太老，读不了 Qwen3 的 tokenizer.json
pip3 install --user --break-system-packages tokenizers==0.22.1
python3 scripts/gen_calib_ids.py --tokenizer ~/qwen3_model/tokenizer.json --out-dir calib_out
```

### 2. x86 导出 ONNX 并用 ACUITY 编译 NBG

在 ACUITY 6.30.22 容器或 chroot 内（Python 3.8 + torch 1.5.1 即可运行导出脚本，无需 `transformers`）：

```bash
# 1) 导出 56 个半块 ONNX、校准集与 ln_weights.npz（有 onnxruntime 会自动校验每个图）
python3 convert/export_half_blocks.py \
  --model-dir /path/to/qwen3_model \
  --calib-ids calib_out/calib_ids.json \
  --official-ids calib_out/official4_ids.json \
  --out-dir work/exp --seq 512 --num-calib 8

# 2) 6 路并行编译 56 个 int16 NBG
export ACUITY_PATH=/root/acuity-toolkit-whl-6.30.22/bin
export VIV_SDK=/root/Vivante_IDE/VivanteIDE5.11.0/cmdtools
python3 convert/acuity_build.py \
  --work-dir work/exp --out-dir work/nbg_out \
  --workers 6 --iterations 8
```

### 3. 开发板编译并启动服务

```bash
sudo apt-get update && sudo apt-get install -y python3-numpy python3-pip gcc
pip3 install --user --break-system-packages tokenizers==0.22.1

cd runtime
bash build.sh     # 生成 libqwen_hybrid_rt.so

# 跑基准测试（含官方 2x2 矩阵和 FP32 余弦验证）
python3 benchmark.py --model-dir ~/qwen_npu/model --nbg-dir ~/qwen_npu/halves28_nbg

# 启动 OpenAI 兼容 HTTP 服务（默认监听 127.0.0.1:8089）
python3 serve_qwen_npu.py --model-dir ~/qwen_npu/model --nbg-dir ~/qwen_npu/halves28_nbg --port 8089
```

调用方式与 OpenAI 完全兼容：

```bash
curl http://127.0.0.1:8089/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3-Embedding-0.6B", "input": ["全志A733的NPU支持哪些精度？", "今天天气很好适合散步"]}'
```

Python 客户端还支持任务指令前缀和 MRL 向量维度裁剪：

```python
from qwen_hybrid_embed import Qwen3HybridEmbedder

emb = Qwen3HybridEmbedder("~/qwen_npu/model", "~/qwen_npu/halves28_nbg")
query = emb.encode("中国的首都是哪里",
                   instruct="Given a web search query, retrieve relevant passages that answer the query")
doc = emb.encode("北京是中国的首都。")
v256 = emb.encode("只想要256维向量", dims=256)  # MRL 截断并重归一化
```

---

## 七、实战踩坑备忘录（给其他想把模型搬上全志 NPU 的同学）

如果你也打算用 ACUITY 给 A733 / T527 这类 Vivante NPU 转模型，下面这几条避坑经验能帮你省下好几个小时：

1. **`--input-size-list` 不要带 batch 维**。ACUITY 会自己补 batch 1。比如输入 `[1, 512, 1024]` 写 `'512,1024'`，写 `'1,512,1024'` 会让后续 `Transpose`/`MatMul` 报维度错误。
2. **生成的 `inputmeta.yml` 要改两处**：把 `category: image` 改成 `category: undefined`，`reverse_channel: true` 改成 `false`。用 `dataset.txt` 每行列出输入对应的 `.npy` 文件路径时，`.npy` 不要带 batch 维（例如存成 `(512,1024)` 和 `(512,512)`，让 inputmeta 里的 `shape` 与之对应）。
3. **外部权重文件名覆盖惨案**：用 `use_external_data_format=True` 导出 ONNX 时，torch 会把外部权重保存为以张量名命名的独立文件（如 `wq`、`wk`、`wg`）。**在同一个目录连续导出多个模型，后一个模型会把前一个模型的权重文件静默覆盖掉！** 当时的表现是 NPU 输出幅度正常（std 差不多）、但余弦是 0，改输入掩码甚至部分输出呈严格线性。一定为每个 ONNX 建独立子目录，并在编译前用 `onnxruntime` 逐个核对原图输出。
4. **路径命名避开张量名**：有个小插曲——`k_proj` 权重在外部文件里叫 `wk`，而我给 ACUITY 指定的输出目录也叫 `.../wk/out`，结果报 `NotADirectoryError`（因为磁盘上已经有个叫 `wk` 的普通文件了）。给工作目录起名时避开 `wq/wk/wv/wg/wu/wd` 这类名字。
5. **老版 `tokenizers` 读不了新模型 JSON**：容器里 `tokenizers==0.10.3` 遇到 Qwen3 的 `TemplateProcessing` post-processor 会报 `PostProcessorWrapper` 解析错误。在板子上升级到 `0.22.1`（遇到系统 `typing_extensions` 冲突时加 `--user --break-system-packages --ignore-installed` 安装到用户目录即可），分词与 NBG 推理解耦，最省心。
6. **chroot 运行 ACUITY 要挂好虚拟文件系统**：从官方 OCI 镜像提取 rootfs 后，用 `chroot` 跑 `pegasus` 前记得 bind mount `proc`、`/dev`、`/dev/pts`、`sys`，否则 `/dev/urandom` 打不开、CPU 信息解析会崩。而且因为 `/root/.bashrc` 对非交互 shell 提前退出，必须通过 `env ACUITY_PATH=... VIV_SDK=... PATH=...` 显式传环境变量。

---

## 八、总结与局限

在 3 TOPS INT8 标称算力的入门级 A733 NPU 上，通过“**NPU int16 矩阵引擎跑全部 Linear/Attention + CPU FP32 精确守护残差与 RMSNorm**”的半块混合方案，我们成功让 **Qwen3-Embedding-0.6B** 跑出了 **平均 0.995 的余弦精度**，官方测试矩阵基本还原。虽然单条 512-token 窗口要 9～10 秒，离桌面 GPU 或服务器 NPU 很远，但它把矩阵计算的负载真正交给了这颗低功耗 NPU，且向量质量足以支撑本地知识库检索（语义排序完全正确）。

仍需明确的限制：
- **固定窗口开销**：编译为 `seq=512` 后，短文本也要跑满 512 个位置。对短文本为主的场景，建议再编译一套 `seq=128` 的 NBG 交替使用。
- **长文本为分块近似**：超过 511 tokens 的文本采用重叠滑窗分块编码再均值池化，没有原生长上下文模型那种跨全篇的全局注意力交互。对超长文档，这属于工程折中。
- **单 NPU 串行**：板子只有一颗 NPU，HTTP 并发请求会串行排队。

如果追求更高吞吐或原生长上下文，后续可以继续探索 KV-cache 静态化的逐 token/分段缓存图，或者把注意力边界层也做更细粒度的精度分配。但对“用边缘盒子离线跑通 Qwen3-Embedding-0.6B”这个目标而言，这套方案已经把路走通了，所有代码和编译脚本都可以直接复现。
