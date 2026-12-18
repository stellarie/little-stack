<div align="center">

# ♡ little-stack ♡

**面向 CPU 與 Vulkan 的輕量級三值運算核心、小語言模型引擎與下游應用~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-stack` (≧∀≦)

</div>

## 這是什麼？

`little-stack` 是一組輕量級推論、訓練與應用儲存庫的總索引。

它將兩大部分整合在同一個生態系下：

- **核心引擎與原生核心（`little-infer`、`little-gemm`、`little-vk`）。** 基於 PyTorch 的預訓練、SFT 與本機 HTTP 服務，底層由 x86-64 AVX2 與 Vulkan 1.3 核心驅動。
- **下游應用（`little-ocr`、`mimi-chess`）。** 體積不到 1 MB 的泛中日韓單字辨識引擎，以及附帶瀏覽器介面的迴圈 Transformer 西洋棋伺服器。

從下表挑選需要的儲存庫並直接複製，再依照各自儲存庫的 README 完成建置或執行 ♡

<p align="center"><img src="docs/stack.zh-TW.png" alt="little-stack 架構總覽圖，上方顯示下游應用 little-ocr 與 mimi-chess，中間顯示本機產物檔案 .locr、.q8pack、tokenizer.json 與 *.bin、model.pt 及 mimi_nnue.bin，下方為 little-infer 核心引擎，最底層為原生核心子模組 little-gemm 與 little-vk。" width="860"></p>

## 儲存庫列表

| 儲存庫 | 關係 | 技術堆疊 / 後端 | 職責 |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | 核心儲存庫 | Python 3.12、PyTorch、`uv` | 訓練並託管小型解碼器模型（`F`、`T`、`M`、`MINI`），提供相容 OpenAI 的本機 API（`127.0.0.1:8092/v1`）。 |
| [little-gemm](https://github.com/stellarie/little-gemm) | `little-infer` 子模組（`gemm/`） | C、CMake、x86-64 AVX2 / FMA / F16C | CPU 矩陣核心（`f32`、`q8`、`t2`、分組 MoE），透過 `ctypes` 供 Python 呼叫。 |
| [little-vk](https://github.com/stellarie/little-vk) | `little-infer` 子模組（`vulkan/`） | C、CMake、Vulkan 1.3、SPIR-V | GPU 運算推論核心與裝置端常駐訓練步（`vkstep`）。 |
| [little-ocr](https://github.com/stellarie/little-ocr) | 獨立同層儲存庫 | Python `>= 3.11`、NumPy、選用 `little_gemm` | 泛中日韓、假名與古籍單字辨識器（`925.8 KB` 磁碟空間，`0.99 MB` 記憶體，推論免 PyTorch）。 |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | `little-infer` 子模組（`mimi-chess/`） | Python `>= 3.12`、CPU 版 PyTorch、FastAPI | 迴圈 Transformer（含 `7` 個 LoRA 專家，共 `8.14M` 參數）、位元棋盤 SWAR NNUE（約 2890 Elo）與網頁介面。 |

## 各層如何銜接

整個生態系分為三層，透過 `ctypes` FFI 與精簡的本機檔案協同運作：

1. **原生核心。** `little-gemm` 加速 CPU 端的 `f32`、`q8`、`t2` 與分組 MoE 運算；`little-vk` 負責 Vulkan 1.3 推論與 `vkstep` 訓練。
2. **核心引擎。** `little-infer` 負責資料準備、BPE 分詞、預訓練、SFT 與本機服務，並透過 `ctypes` 呼叫兩個原生子模組。
3. **下游應用。** `little-ocr` 可選用 `little_t2_gemm` 與 `little_q8_gemv`（缺少時自動退回 NumPy）；`mimi-chess` 託管由 `little-infer` 訓練的迴圈 Transformer。

### 關鍵產物格式

| 產物 | 產生端 | 使用端 | 內容說明 |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | `v2 Nano` 三值視覺骨幹（3,200 類實測為 `235.5 KB`）。 |
| `.q8pack` | `little-ocr` | `little-ocr` | 解耦的 `q8` 餘弦原型表（`136 B/prototype`，3,200 類實測為 `690.3 KB`）。 |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192 詞表位元組級 BPE 分詞器，以及扁平 `uint16` 或對話 token 分片。 |
| `model.pt` | `little-infer` | `little-infer`、`mimi-chess` | 預訓練或 SFT 階段儲存的 PyTorch 模型檢查點。 |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `MKB1` 16 王桶（`H=128`）位元棋盤 SWAR NNUE 權重，用於 `depth >= 6`。 |

## 快速複製 (｀ω´)ゞ

> (´ ˘ `) 本儲存庫僅作為工作區索引。根目錄 `.gitignore` 已忽略 `little-infer/` 與 `little-ocr/`，請直接複製目標儲存庫，不要依賴根目錄子模組。

### 1. 複製核心引擎（含子模組）

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

此指令會一併抓下 `little-infer` 以及 `gemm/`、`vulkan/` 和 `mimi-chess/`。

### 2. 單獨複製 OCR 引擎

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

請依 `little-ocr` 的 README 安裝相依套件；推論階段可在 CPU 上直接執行，無需 PyTorch。

### 3. 單獨複製西洋棋伺服器

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

當你只需要執行或部署 FastAPI 西洋棋伺服器時，使用這個指令即可。

## 授權條款

MIT © stellarie. Made with ♡ (≧∀≦)

根目錄尚未提交獨立的 `LICENSE` 檔案；各連結儲存庫的授權狀態請以對應儲存庫為準。
