<div align="center">

# ♡ little-stack ♡

**面向 CPU 与 Vulkan 的轻量级三值计算内核、小语言模型引擎及下游应用~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-stack` (≧∀≦)

</div>

## 这是什么？

`little-stack` 是一组轻量级推理、训练与应用仓库的总索引。

它将两大部分汇集在同一生态下：

- **核心引擎与原生内核（`little-infer`、`little-gemm`、`little-vk`）。** 零依赖 Rust 引擎与原生 C11/AVX2、Vulkan 1.3/SPIR-V 内核，通过 C FFI 直接链接（零 Python/PyTorch）。
- **下游应用（`little-ocr`、`little-mei`、`mimi-chess`）。** 零 Python 的原生 Rust 泛中日韩单字识别与训练引擎、零 Python Rust 模块化三值专用卡带工作区，以及带浏览器界面的循环 Transformer 国际象棋服务器。

在下表中挑选所需仓库并直接克隆，随后按照各自仓库的 README 完成构建或运行 ♡

<p align="center"><img src="docs/stack.zh-CN.png" alt="little-stack 架构总览图，上方展示下游应用 little-ocr 与 mimi-chess，中间展示本地产物文件 .locr、.q8pack、tokenizer.json 与 *.bin、model.pt 及 mimi_nnue.bin，下方为 little-infer 核心引擎，最底层为原生内核子模块 little-gemm 与 little-vk。" width="860"></p>

## 仓库列表

| 仓库 | 关系 | 技术栈 / 后端 | 职责 |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | 核心仓库 | Rust（`cargo build --release`）、C FFI | 零依赖 Rust 引擎（`LINF` 二进制格式，兼容 OpenAI 的本地 HTTP 服务器 `127.0.0.1:8092/v1`），通过 C FFI 直接链接 `little-gemm` 与 `little-vk`（零 Python/PyTorch）。 |
| [little-gemm](https://github.com/stellarie/little-gemm) | `little-infer` 子模块（`gemm/`） | C11、CMake、x86-64 AVX2 / FMA / F16C | 原生 CPU 矩阵内核（`f32`、`q8`、`t2`、分组 MoE），提供共享/静态 C ABI（`LITTLE_GEMM_STATIC`）与原生 C 测试/基准测试（零 Python）。 |
| [little-vk](https://github.com/stellarie/little-vk) | `little-infer` 子模块（`vulkan/`） | C、CMake、Vulkan 1.3、34 个 GLSL / 369 个 SPIR-V 变体、Rust（`little-vk`） | 原生 Vulkan 1.3 C 宿主、34 个 GLSL 计算着色器 / 369 个 SPIR-V 变体（含带 FP16 KV-cache 的 GQA 解码/预填充注意力、批量 argmax 与多行 `t2` GEMV）及零依赖 Rust crate（含 `lion_slim`、`t2_qat_quant`、`LoopCheckpoint` 与 `vk <-> gemm` `t2` 重排器；零 Python）。 |
| [little-ocr](https://github.com/stellarie/little-ocr) | 独立同级仓库 | Rust（`native/Cargo.toml`，6 个 crate）、可选 `little_gemm` C FFI | 100% 原生零 Python Rust 泛中日韩、假名与古籍单字识别及训练引擎（10,084 类 `nano_wide` `q8` 占用 `3.93 MB` 磁盘 / `3.62 MB` 推理内存；训练峰值内存 `74.53 MB`）。 |
| [little-mei](https://github.com/stellarie/little-mei) | 独立同级仓库 | Rust（7 个 crate 工作区）、`little-gemm` + `little-vk` C FFI | 零 Python Rust 工作区（`mei-core`、`mei-gguf`、`mei-blt`、`mei-distill`、`mei-runtime`、`mei-train`、`mei-bonsai`），面向常驻内存低于 100 MB 的模块化三值（`t2`/`q8`）专用 `.mei` 卡带，结合 `little-gemm` CPU 推理、`little-vk` Vulkan 1.3 QAT 训练与 `Ternary-Bonsai-8B` GPU KV-cache 蒸馏，以及带 O(1) L1/L2/L3 记忆的约 100M 字节潜变量 Transformer（`mei-blt`）。 |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | `little-infer` 子模块（`mimi-chess/`） | Python `>= 3.12`、CPU 版 PyTorch、FastAPI | 循环 Transformer（含 `7` 个 LoRA 专家，共 `8.14M` 参数）、位棋盘 SWAR NNUE（约 2890 Elo）及网页界面。 |

## 各层如何衔接

整个生态分为三层，通过直接 C FFI 与紧凑的本地文件协同工作：

1. **原生内核。** `little-gemm` 通过共享/静态 C ABI（`LITTLE_GEMM_STATIC`）加速 CPU 端的 `f32`、`q8`、`t2` 与分组 MoE 运算，并附带原生 C 测试与基准测试；`little-vk` 提供原生 Vulkan 1.3 C 宿主、34 个 GLSL 计算着色器 / 369 个 SPIR-V 变体（含带 FP16 KV-cache 的 GQA 解码/预填充注意力、批量 argmax 与多行 `t2` GEMV）及零依赖 Rust crate（含 `lion_slim`、`t2_qat_quant`、`LoopCheckpoint` 与 `vk <-> gemm` `t2` 重排器）。
2. **核心引擎。** `little-infer` 是零依赖 Rust 引擎（`cargo build --release`），负责 `LINF` 二进制检查点、分词、训练与兼容 OpenAI 的本地 HTTP 服务（`127.0.0.1:8092/v1`），通过 C FFI 直接链接两个原生子模块，无需 Python 或 PyTorch。
3. **下游应用。** `little-ocr` 可选通过运行时校验的动态 C FFI 加载 `little_gemm`（缺失时自动回退至纯 Rust）；`little-mei` 结合 `little-gemm` CPU 推理、`little-vk` Vulkan 1.3 QAT 训练与 `Ternary-Bonsai-8B` GPU KV-cache 蒸馏，以及带 O(1) L1/L2/L3 记忆的约 100M `mei-blt` 架构驱动 `.mei` 卡带；`mimi-chess` 托管循环 Transformer 国际象棋引擎与网页界面。

### 关键产物格式

| 产物 | 生成方 | 使用方 | 内容说明 |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | 支持 `fp32`、`t2` 或 `q8` 的视觉主干（`nano`：`230 KB` `t2`；`nano_wide`：`668 KB` `t2` / `1.75 MB` `q8`）。 |
| `.q8pack` | `little-ocr` | `little-ocr` | 解耦的 `q8` 余弦原型表（`136 B/prototype`），可拆分为模块化分包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）。 |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192 词表字节级 BPE 分词器，以及扁平 `uint16` 或对话 token 分片。 |
| `*.linf`（`LINF`） | `little-infer` | `little-infer` | 面向零 Python Rust 推理与训练的原生 `LINF` 二进制模型与检查点格式。 |
| `.mei` | `little-mei` | `little-mei` | 面向 `little-mei` 的模块化、常驻内存低于 100 MB 的三值（`t2`/`q8`）专用卡带。 |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `MKB1` 16 王桶（`H=128`）位棋盘 SWAR NNUE 权重，用于 `depth >= 6`。 |

## 快速克隆 (｀ω´)ゞ

> (´ ˘ `) 本仓库仅作工作区索引。根目录 `.gitignore` 已忽略 `little-infer/`、`little-ocr/` 与 `little-mei/`，请直接克隆目标仓库，不要依赖根目录子模块。

### 1. 克隆核心引擎（含子模块）

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

该命令会一并拉取 `little-infer` 以及 `gemm/`、`vulkan/` 和 `mimi-chess/`。

### 2. 单独克隆 OCR 引擎

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

使用 `cd native && cargo build --release -p ocr-cli` 构建；推理与训练均在 CPU 上原生运行，无需 Python 或 PyTorch。

### 3. 单独克隆国际象棋服务器

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

当你仅需运行或部署 FastAPI 国际象棋服务器时，使用此方式即可。

### 4. 单独克隆 `little-mei`

```bash
git clone https://github.com/stellarie/little-mei.git && cd little-mei
```

使用 `cargo build --release` 构建；零 Python 原生运行常驻内存低于 100 MB 的模块化三值（`.mei`）专用卡带。

## 许可证

MIT © stellarie. Made with ♡ (≧∀≦)

根目录暂未提交独立的 `LICENSE` 文件；各关联仓库的许可状态请以对应仓库为准。
