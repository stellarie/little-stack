<div align="center">

# ♡ little-stack ♡

**面向 CPU 与 Vulkan 的轻量级三值计算内核、小语言模型引擎及下游应用~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-stack` (≧∀≦)

</div>

## 这是什么？

`little-stack` 是一组轻量级推理、训练与应用仓库的总索引。

它将两大部分汇集在同一生态下：

- **核心引擎与原生内核（`little-infer`、`little-gemm`、`little-vk`）。** 基于 PyTorch 的预训练、SFT 与本地 HTTP 服务，底层由 x86-64 AVX2 与 Vulkan 1.3 内核驱动。
- **下游应用（`little-ocr`、`mimi-chess`）。** 体积不足 1 MB 的泛中日韩单字识别引擎，以及带浏览器界面的循环 Transformer 国际象棋服务器。

在下表中挑选所需仓库并直接克隆，随后按照各自仓库的 README 完成构建或运行 ♡

<p align="center"><img src="docs/stack.zh-CN.png" alt="little-stack 架构总览图，上方展示下游应用 little-ocr 与 mimi-chess，中间展示本地产物文件 .locr、.q8pack、tokenizer.json 与 *.bin、model.pt 及 mimi_nnue.bin，下方为 little-infer 核心引擎，最底层为原生内核子模块 little-gemm 与 little-vk。" width="860"></p>

## 仓库列表

| 仓库 | 关系 | 技术栈 / 后端 | 职责 |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | 核心仓库 | Python 3.12、PyTorch、`uv` | 训练并托管小型解码器模型（`F`、`T`、`M`、`MINI`），提供兼容 OpenAI 的本地 API（`127.0.0.1:8092/v1`）。 |
| [little-gemm](https://github.com/stellarie/little-gemm) | `little-infer` 子模块（`gemm/`） | C、CMake、x86-64 AVX2 / FMA / F16C | CPU 矩阵内核（`f32`、`q8`、`t2`、分组 MoE），通过 `ctypes` 供 Python 调用。 |
| [little-vk](https://github.com/stellarie/little-vk) | `little-infer` 子模块（`vulkan/`） | C、CMake、Vulkan 1.3、SPIR-V | GPU 计算推理内核与设备端常驻训练步（`vkstep`）。 |
| [little-ocr](https://github.com/stellarie/little-ocr) | 独立同级仓库 | Python `>= 3.11`、NumPy、可选 `little_gemm` | 泛中日韩、假名与古籍单字识别器（`925.8 KB` 磁盘占用，`0.99 MB` 内存，推理无需 PyTorch）。 |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | `little-infer` 子模块（`mimi-chess/`） | Python `>= 3.12`、CPU 版 PyTorch、FastAPI | 循环 Transformer（含 `7` 个 LoRA 专家，共 `8.14M` 参数）、位棋盘 SWAR NNUE（约 2890 Elo）及网页界面。 |

## 各层如何衔接

整个生态分为三层，通过 `ctypes` FFI 与紧凑的本地文件协同工作：

1. **原生内核。** `little-gemm` 加速 CPU 端的 `f32`、`q8`、`t2` 与分组 MoE 运算；`little-vk` 负责 Vulkan 1.3 推理与 `vkstep` 训练。
2. **核心引擎。** `little-infer` 负责数据准备、BPE 分词、预训练、SFT 与本地服务，并通过 `ctypes` 调用两个原生子模块。
3. **下游应用。** `little-ocr` 可选复用 `little_t2_gemm` 与 `little_q8_gemv`（缺失时自动回退至 NumPy）；`mimi-chess` 托管由 `little-infer` 训练的循环 Transformer。

### 关键产物格式

| 产物 | 生成方 | 使用方 | 内容说明 |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | `v2 Nano` 三值视觉主干（3,200 类实测为 `235.5 KB`）。 |
| `.q8pack` | `little-ocr` | `little-ocr` | 解耦的 `q8` 余弦原型表（`136 B/prototype`，3,200 类实测为 `690.3 KB`）。 |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192 词表字节级 BPE 分词器，以及扁平 `uint16` 或对话 token 分片。 |
| `model.pt` | `little-infer` | `little-infer`、`mimi-chess` | 预训练或 SFT 阶段保存的 PyTorch 模型检查点。 |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `MKB1` 16 王桶（`H=128`）位棋盘 SWAR NNUE 权重，用于 `depth >= 6`。 |

## 快速克隆 (｀ω´)ゞ

> (´ ˘ `) 本仓库仅作工作区索引。根目录 `.gitignore` 已忽略 `little-infer/` 与 `little-ocr/`，请直接克隆目标仓库，不要依赖根目录子模块。

### 1. 克隆核心引擎（含子模块）

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

该命令会一并拉取 `little-infer` 以及 `gemm/`、`vulkan/` 和 `mimi-chess/`。

### 2. 单独克隆 OCR 引擎

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

请按 `little-ocr` 的 README 安装依赖；推理阶段可在 CPU 上直接运行，无需 PyTorch。

### 3. 单独克隆国际象棋服务器

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

当你仅需运行或部署 FastAPI 国际象棋服务器时，使用此方式即可。

## 许可证

MIT © stellarie. Made with ♡ (≧∀≦)

根目录暂未提交独立的 `LICENSE` 文件；各关联仓库的许可状态请以对应仓库为准。
