<div align="center">

# ♡ little-stack ♡

**面向 CPU 與 Vulkan 的輕量級三值運算核心、小語言模型引擎與下游應用~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-stack` (≧∀≦)

</div>

## 這是什麼？

`little-stack` 是一組輕量級推論、訓練與應用儲存庫的總索引。

它將兩大部分整合在同一個生態系下：

- **核心引擎與原生核心（`little-infer`、`little-gemm`、`little-vk`）。** 零相依 Rust 引擎與原生 C11/AVX2、Vulkan 1.3/SPIR-V 核心，透過 C FFI 直接連結（零 Python/PyTorch）。
- **下游應用（`little-ocr`、`little-mei`、`mimi-chess`）。** 零 Python 的原生 Rust 泛中日韓單字辨識與訓練引擎、零 Python Rust 模組化三值專用卡匣工作區，以及附帶瀏覽器介面的迴圈 Transformer 西洋棋伺服器。

從下表挑選需要的儲存庫並直接複製，再依照各自儲存庫的 README 完成建置或執行 ♡

<p align="center"><img src="docs/stack.zh-TW.png" alt="little-stack 架構總覽圖，上方顯示下游應用 little-ocr 與 mimi-chess，中間顯示本機產物檔案 .locr、.q8pack、tokenizer.json 與 *.bin、model.pt 及 mimi_nnue.bin，下方為 little-infer 核心引擎，最底層為原生核心子模組 little-gemm 與 little-vk。" width="860"></p>

## 儲存庫列表

| 儲存庫 | 關係 | 技術堆疊 / 後端 | 職責 |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | 核心儲存庫 | Rust（`cargo build --release`）、C FFI | 零相依 Rust 引擎（`LINF` 二進位格式，相容 OpenAI 的本機 HTTP 伺服器 `127.0.0.1:8092/v1`），透過 C FFI 直接連結 `little-gemm` 與 `little-vk`（零 Python/PyTorch）。 |
| [little-gemm](https://github.com/stellarie/little-gemm) | `little-infer` 子模組（`gemm/`） | C11、CMake、x86-64 AVX2 / FMA / F16C | 原生 CPU 矩陣核心（`f32`、`q8`、`t2`、分組 MoE），提供共享/靜態 C ABI（`LITTLE_GEMM_STATIC`）與原生 C 測試/基準測試（零 Python）。 |
| [little-vk](https://github.com/stellarie/little-vk) | `little-infer` 子模組（`vulkan/`） | C、CMake、Vulkan 1.3、40 個 GLSL / 383 個 SPIR-V 變體、Rust（`little-vk`） | 原生 Vulkan 1.3 C 宿主、40 個 GLSL 運算著色器 / 383 個 SPIR-V 變體（含附帶 FP16 KV-cache 的 GQA 解碼/預填注意力、批次 argmax 與多列 `t2` GEMV）及零相依 Rust crate（含 `lion_slim`、`t2_qat_quant`、`LoopCheckpoint` 與 `vk <-> gemm` `t2` 重排器；零 Python）。 |
| [little-ocr](https://github.com/stellarie/little-ocr) | 獨立同層儲存庫 | Rust（`native/Cargo.toml`，6 個 crate）、選用 `little_gemm` C FFI | 100% 原生零 Python Rust 泛中日韓、假名與古籍單字辨識及訓練引擎（10,084 類 `nano_wide` `q8` 佔用 `3.93 MB` 磁碟 / `3.62 MB` 推論記憶體；訓練峰值記憶體 `74.53 MB`）。 |
| [little-mei](https://github.com/stellarie/little-mei) | 獨立同層儲存庫 | Rust（7 個 crate 工作區）、`little-gemm` + `little-vk` C FFI | 零 Python Rust 工作區（`mei-core`、`mei-gguf`、`mei-blt`、`mei-distill`、`mei-runtime`、`mei-train`、`mei-bonsai`），面向常駐記憶體低於 100 MB 的模組化三值（`t2`/`q8`）專用 `.mei` 卡匣，結合 `little-gemm` CPU 推論、`little-vk` Vulkan 1.3 QAT 訓練與 `Ternary-Bonsai-8B` GPU KV-cache 蒸餾，以及附帶 O(1) L1/L2/L3 記憶的約 100M 位元組潛變數 Transformer（`mei-blt`）。 |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | `little-infer` 子模組（`mimi-chess/`） | Python `>= 3.12`、CPU 版 PyTorch、FastAPI | 迴圈 Transformer（含 `7` 個 LoRA 專家，共 `8.14M` 參數）、位元棋盤 SWAR NNUE（約 2890 Elo）與網頁介面。 |

## 各層如何銜接

整個生態系分為三層，透過直接 C FFI 與精簡的本機檔案協同運作：

1. **原生核心。** `little-gemm` 透過共享/靜態 C ABI（`LITTLE_GEMM_STATIC`）加速 CPU 端的 `f32`、`q8`、`t2` 與分組 MoE 運算，並附帶原生 C 測試與基準測試；`little-vk` 提供原生 Vulkan 1.3 C 宿主、40 個 GLSL 運算著色器 / 383 個 SPIR-V 變體（含附帶 FP16 KV-cache 的 GQA 解碼/預填注意力、批次 argmax 與多列 `t2` GEMV）及零相依 Rust crate（含 `lion_slim`、`t2_qat_quant`、`LoopCheckpoint` 與 `vk <-> gemm` `t2` 重排器）。
2. **核心引擎。** `little-infer` 是零相依 Rust 引擎（`cargo build --release`），負責 `LINF` 二進位檢查點、分詞、訓練與相容 OpenAI 的本機 HTTP 服務（`127.0.0.1:8092/v1`），透過 C FFI 直接連結兩個原生子模組，無需 Python 或 PyTorch。
3. **下游應用。** `little-ocr` 可選透過執行期驗證的動態 C FFI 載入 `little_gemm`（缺少時自動退回純 Rust）；`little-mei` 結合 `little-gemm` CPU 推論、`little-vk` Vulkan 1.3 QAT 訓練與 `Ternary-Bonsai-8B` GPU KV-cache 蒸餾，以及附帶 O(1) L1/L2/L3 記憶的約 100M `mei-blt` 架構驅動 `.mei` 卡匣；`mimi-chess` 託管迴圈 Transformer 西洋棋引擎與網頁介面。

### 關鍵產物格式

| 產物 | 產生端 | 使用端 | 內容說明 |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | 支援 `fp32`、`t2` 或 `q8` 的視覺骨幹（`nano`：`230 KB` `t2`；`nano_wide`：`668 KB` `t2` / `1.75 MB` `q8`）。 |
| `.q8pack` | `little-ocr` | `little-ocr` | 解耦的 `q8` 餘弦原型表（`136 B/prototype`），可拆分為模組化分包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）。 |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192 詞表位元組級 BPE 分詞器，以及扁平 `uint16` 或對話 token 分片。 |
| `*.linf`（`LINF`） | `little-infer` | `little-infer` | 面向零 Python Rust 推論與訓練的原生 `LINF` 二進位模型與檢查點格式。 |
| `.mei` | `little-mei` | `little-mei` | 面向 `little-mei` 的模組化、常駐記憶體低於 100 MB 的三值（`t2`/`q8`）專用卡匣。 |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `MKB1` 16 王桶（`H=128`）位元棋盤 SWAR NNUE 權重，用於 `depth >= 6`。 |

## 快速複製 (｀ω´)ゞ

> (´ ˘ `) 本儲存庫僅作為工作區索引。根目錄 `.gitignore` 已忽略 `little-infer/`、`little-ocr/` 與 `little-mei/`，請直接複製目標儲存庫，不要依賴根目錄子模組。

### 1. 複製核心引擎（含子模組）

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

此指令會一併抓下 `little-infer` 以及 `gemm/`、`vulkan/` 和 `mimi-chess/`。

### 2. 單獨複製 OCR 引擎

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

使用 `cd native && cargo build --release -p ocr-cli` 建置；推論與訓練皆在 CPU 上原生執行，無需 Python 或 PyTorch。

### 3. 單獨複製西洋棋伺服器

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

當你只需要執行或部署 FastAPI 西洋棋伺服器時，使用這個指令即可。

### 4. 單獨複製 `little-mei`

```bash
git clone https://github.com/stellarie/little-mei.git && cd little-mei
```

使用 `cargo build --release` 建置；零 Python 原生執行常駐記憶體低於 100 MB 的模組化三值（`.mei`）專用卡匣。

## 授權條款

MIT © stellarie. Made with ♡ (≧∀≦)

根目錄尚未提交獨立的 `LICENSE` 檔案；各連結儲存庫的授權狀態請以對應儲存庫為準。
