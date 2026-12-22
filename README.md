<div align="center">

# ♡ little-stack ♡

**Tiny ternary compute kernels, a small-LLM engine, and downstream apps on CPU and Vulkan~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-stack` (≧∀≦)

</div>

## What is this?

`little-stack` is the umbrella index for a small family of lightweight inference, training, and application repositories.

It brings together two layers under one roof:

- **Core engine and native kernels (`little-infer`, `little-gemm`, `little-vk`).** Zero-dependency Rust engine and native C11/AVX2 and Vulkan 1.3/SPIR-V kernels linked directly over C FFI (zero Python/PyTorch).
- **Downstream apps (`little-ocr`, `little-mei`, `mimi-chess`).** A native zero-Python Rust Pan-CJK character recogniser and trainer, a zero-Python Rust modular ternary specialist cartridge workspace, and a Looped Transformer chess server with a browser UI.

Pick a repository below, clone it directly, and follow its README to build or run ♡

<p align="center"><img src="docs/stack.png" alt="Architecture of little-stack showing downstream apps little-ocr and mimi-chess at the top, local artifact files .locr, .q8pack, tokenizer.json and *.bin, model.pt, and mimi_nnue.bin in the middle, the little-infer core engine below them, and the native kernel submodules little-gemm and little-vk at the bottom." width="860"></p>

## Repositories

| Repository | Relation | Stack / backend | Role |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | Core repo | Rust (`cargo build --release`), C FFI | Zero-dependency Rust engine (`LINF` binary format, OpenAI-compatible HTTP server on `127.0.0.1:8092/v1`) directly linking `little-gemm` and `little-vk` over C FFI (zero Python/PyTorch). |
| [little-gemm](https://github.com/stellarie/little-gemm) | Submodule of `little-infer` (`gemm/`) | C11, CMake, x86-64 AVX2 / FMA / F16C | Native CPU matrix kernels (`f32`, `q8`, `t2`, grouped MoE) with shared/static C ABI (`LITTLE_GEMM_STATIC`) and native C tests/benchmarks (zero Python). |
| [little-vk](https://github.com/stellarie/little-vk) | Submodule of `little-infer` (`vulkan/`) | C, CMake, Vulkan 1.3, 40 GLSL / 383 SPIR-V variants, Rust (`little-vk`) | Native Vulkan 1.3 C host, 40 GLSL compute shaders / 383 SPIR-V variants (including GQA decode/prefill attention with FP16 KV-cache, batched argmax, and multi-row `t2` GEMV), and zero-dependency Rust crate (`lion_slim`, `t2_qat_quant`, `LoopCheckpoint`, `vk <-> gemm` `t2` repacker; zero Python). |
| [little-ocr](https://github.com/stellarie/little-ocr) | Standalone sibling repo | Rust (`native/Cargo.toml`, 6 crates), optional `little_gemm` C FFI | 100% native zero-Python Rust Pan-CJK, Kana, and historical script recogniser and trainer (`3.93 MB` disk / `3.62 MB` RAM for 10,084-class `nano_wide` `q8`; `74.53 MB` peak training RAM). |
| [little-mei](https://github.com/stellarie/little-mei) | Standalone sibling repo | Rust (7-crate workspace), `little-gemm` + `little-vk` C FFI | Zero-Python Rust workspace (`mei-core`, `mei-gguf`, `mei-blt`, `mei-distill`, `mei-runtime`, `mei-train`, `mei-bonsai`) for modular, sub-100 MB resident-RAM ternary (`t2`/`q8`) specialist `.mei` cartridges, combining `little-gemm` CPU inference, `little-vk` Vulkan 1.3 QAT training & `Ternary-Bonsai-8B` GPU KV-cached distillation, and a ~100M Byte Latent Transformer (`mei-blt`) with O(1) L1/L2/L3 memory. |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | Submodule of `little-infer` (`mimi-chess/`) | Python `>= 3.12`, CPU PyTorch, FastAPI | Looped Transformer (`8.14M` params with `7` LoRA experts) plus bitboard SWAR NNUE (~2890 Elo) and web UI. |

## How the stack connects

The ecosystem splits into three clean layers connected by direct C FFI and compact local files:

1. **Native kernels.** `little-gemm` accelerates CPU `f32`, `q8`, `t2`, and grouped MoE ops via a shared/static C ABI (`LITTLE_GEMM_STATIC`) with native C tests and benchmarks; `little-vk` provides a native Vulkan 1.3 C host, 40 GLSL compute shaders / 383 SPIR-V variants (including GQA decode/prefill attention with FP16 KV-cache, batched argmax, and multi-row `t2` GEMV), and a zero-dependency Rust crate (`lion_slim`, `t2_qat_quant`, `LoopCheckpoint`, and `vk <-> gemm` `t2` repacker).
2. **Core engine.** `little-infer` is a zero-dependency Rust engine (`cargo build --release`) handling `LINF` binary checkpoints, tokenization, training, and local OpenAI-compatible HTTP serving (`127.0.0.1:8092/v1`), directly linking both native submodules over C FFI with zero Python or PyTorch.
3. **Downstream apps.** `little-ocr` optionally loads `little_gemm` over runtime-validated dynamic C FFI (with automatic pure-Rust fallback); `little-mei` combines `little-gemm` CPU inference, `little-vk` Vulkan 1.3 QAT training and `Ternary-Bonsai-8B` GPU KV-cached distillation, and a ~100M Byte Latent Transformer (`mei-blt`) with O(1) L1/L2/L3 memory for `.mei` cartridges; `mimi-chess` serves a Looped Transformer chess engine and web UI.

### Key artifact formats

| Artifact | Producer | Consumer | Contents |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | Vision backbone in `fp32`, `t2`, or `q8` (`nano`: `230 KB` `t2`; `nano_wide`: `668 KB` `t2` / `1.75 MB` `q8`). |
| `.q8pack` | `little-ocr` | `little-ocr` | Decoupled `q8` cosine-prototype table (`136 B/prototype`) sliced into modular packs (`jp_core`, `jp_extended`, `zh_sc`, `zh_tc`, `pan_cjk_10k`). |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192-token byte-level BPE tokenizer and flat `uint16` or chat token shards. |
| `*.linf` (`LINF`) | `little-infer` | `little-infer` | Native `LINF` binary model and checkpoint format for zero-Python Rust inference and training. |
| `.mei` | `little-mei` | `little-mei` | Modular, sub-100 MB resident-RAM ternary (`t2`/`q8`) specialist cartridge for `little-mei`. |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `MKB1` 16-king-bucket (`H=128`) bitboard SWAR NNUE weights for `depth >= 6`. |

## Quick clone (｀ω´)ゞ

> (´ ˘ `) This repository is a workspace index only. Its `.gitignore` excludes `little-infer/`, `little-ocr/`, and `little-mei/`, so clone the target repository directly instead of expecting root submodules.

### 1. Clone the core engine (with submodules)

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

This checks out `little-infer` together with `gemm/`, `vulkan/`, and `mimi-chess/`.

### 2. Clone the OCR engine standalone

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

Build with `cd native && cargo build --release -p ocr-cli`; inference and training run natively on CPU with zero Python or PyTorch.

### 3. Clone the chess server standalone

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

Use this when you only want to run or deploy the FastAPI chess server.

### 4. Clone `little-mei` standalone

```bash
git clone https://github.com/stellarie/little-mei.git && cd little-mei
```

Build with `cargo build --release` for modular, sub-100 MB resident-RAM ternary (`.mei`) specialist cartridges with zero Python.

## License

MIT © stellarie. Made with ♡ (≧∀≦)

No separate root `LICENSE` file is committed yet; check each linked repository for its own license status.
