<div align="center">

# ♡ little-stack ♡

**Tiny ternary compute kernels, a small-LLM engine, and downstream apps on CPU and Vulkan~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-stack` (≧∀≦)

</div>

## What is this?

`little-stack` is the umbrella index for a small family of lightweight inference, training, and application repositories.

It brings together two layers under one roof:

- **Core engine and native kernels (`little-infer`, `little-gemm`, `little-vk`).** PyTorch pretraining, SFT, and local HTTP serving backed by x86-64 AVX2 and Vulkan 1.3 kernels.
- **Downstream apps (`little-ocr`, `mimi-chess`).** A sub-1 MB Pan-CJK character recogniser and a Looped Transformer chess server with a browser UI.

Pick a repository below, clone it directly, and follow its README to build or run ♡

<p align="center"><img src="docs/stack.png" alt="Architecture of little-stack showing downstream apps little-ocr and mimi-chess at the top, local artifact files .locr, .q8pack, tokenizer.json and *.bin, model.pt, and mimi_nnue.bin in the middle, the little-infer core engine below them, and the native kernel submodules little-gemm and little-vk at the bottom." width="860"></p>

## Repositories

| Repository | Relation | Stack / backend | Role |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | Core repo | Python 3.12, PyTorch, `uv` | Trains and serves small decoder models (`F`, `T`, `M`, `MINI`) with an OpenAI-compatible API (`127.0.0.1:8092/v1`). |
| [little-gemm](https://github.com/stellarie/little-gemm) | Submodule of `little-infer` (`gemm/`) | C, CMake, x86-64 AVX2 / FMA / F16C | CPU matrix kernels (`f32`, `q8`, `t2`, grouped MoE) exposed to Python over `ctypes`. |
| [little-vk](https://github.com/stellarie/little-vk) | Submodule of `little-infer` (`vulkan/`) | C, CMake, Vulkan 1.3, SPIR-V | GPU compute inference kernels and a device-resident training step (`vkstep`). |
| [little-ocr](https://github.com/stellarie/little-ocr) | Standalone sibling repo | Python `>= 3.11`, NumPy, optional `little_gemm` | Single-character Pan-CJK, Kana, and historical script recogniser (`925.8 KB` disk, `0.99 MB` RAM, no PyTorch at inference). |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | Submodule of `little-infer` (`mimi-chess/`) | Python `>= 3.12`, CPU PyTorch, FastAPI | Looped Transformer (`8.14M` params with `7` LoRA experts) plus bitboard SWAR NNUE (~2890 Elo) and web UI. |

## How the stack connects

The ecosystem splits into three clean layers connected by `ctypes` FFI and compact local files:

1. **Native kernels.** `little-gemm` accelerates CPU `f32`, `q8`, `t2`, and grouped MoE ops; `little-vk` runs Vulkan 1.3 inference and `vkstep` training.
2. **Core engine.** `little-infer` handles data prep, BPE tokenization, pretraining, SFT, and local serving, calling both native submodules over `ctypes`.
3. **Downstream apps.** `little-ocr` optionally reuses `little_t2_gemm` and `little_q8_gemv` (with automatic NumPy fallback); `mimi-chess` serves a Looped Transformer trained in `little-infer`.

### Key artifact formats

| Artifact | Producer | Consumer | Contents |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | `v2 Nano` ternary vision backbone (`235.5 KB` in the 3,200-class run). |
| `.q8pack` | `little-ocr` | `little-ocr` | Decoupled `q8` cosine-prototype table (`136 B/prototype`, `690.3 KB` in the 3,200-class run). |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192-token byte-level BPE tokenizer and flat `uint16` or chat token shards. |
| `model.pt` | `little-infer` | `little-infer`, `mimi-chess` | PyTorch model checkpoint saved during pretraining or SFT. |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `MKB1` 16-king-bucket (`H=128`) bitboard SWAR NNUE weights for `depth >= 6`. |

## Quick clone (｀ω´)ゞ

> (´ ˘ `) This repository is a workspace index only. Its `.gitignore` excludes `little-infer/` and `little-ocr/`, so clone the target repository directly instead of expecting root submodules.

### 1. Clone the core engine (with submodules)

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

This checks out `little-infer` together with `gemm/`, `vulkan/`, and `mimi-chess/`.

### 2. Clone the OCR engine standalone

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

Install dependencies from `little-ocr`'s README; inference runs on CPU without PyTorch.

### 3. Clone the chess server standalone

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

Use this when you only want to run or deploy the FastAPI chess server.

## License

MIT © stellarie. Made with ♡ (≧∀≦)

No separate root `LICENSE` file is committed yet; check each linked repository for its own license status.
