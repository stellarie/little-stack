<div align="center">

# ♡ little-stack ♡

**CPU・Vulkan 向けの軽量な 3 値演算カーネル、小型 LLM エンジン、および下流アプリケーション~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-stack` (≧∀≦)

</div>

## これは何ですか？

`little-stack` は、軽量な推論・学習・アプリケーション用リポジトリ群をまとめた総合インデックスです。

次の 2 つのレイヤーをひとつにまとめています。

- **コアエンジンとネイティブカーネル（`little-infer`、`little-gemm`、`little-vk`）。** C FFI 経由でネイティブ C11/AVX2 および Vulkan 1.3/SPIR-V カーネルを直接リンクする、依存関係ゼロの Rust エンジン（Python・PyTorch 不要）。
- **下流アプリケーション（`little-ocr`、`little-mei`、`mimi-chess`）。** Python 不要のネイティブ Rust 製 汎 CJK 文字認識・学習エンジン、Python 不要の Rust 製モジュラー 3 値特化カートリッジワークスペース、およびブラウザ UI 付きの Looped Transformer チェスサーバーを含みます。

以下のリポジトリから目的のものを選んで直接クローンし、各 README に沿ってビルドまたは実行してください ♡

<p align="center"><img src="docs/stack.ja.png" alt="little-stack のアーキテクチャ図。上部に下流アプリケーションの little-ocr と mimi-chess、中央にローカルアーティファクトファイルの .locr、.q8pack、tokenizer.json と *.bin、model.pt、mimi_nnue.bin、その下にコアエンジンの little-infer、最下部にネイティブカーネルサブモジュールの little-gemm と little-vk を配置しています。" width="860"></p>

## リポジトリ一覧

| リポジトリ | 関係 | スタック / バックエンド | 役割 |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | コアリポジトリ | Rust（`cargo build --release`）, C FFI | `little-gemm` と `little-vk` を C FFI で直接リンクする依存関係ゼロの Rust エンジン（`LINF` バイナリ形式、OpenAI 互換 HTTP サーバー `127.0.0.1:8092/v1`、Python・PyTorch 不要）。 |
| [little-gemm](https://github.com/stellarie/little-gemm) | `little-infer` のサブモジュール（`gemm/`） | C11, CMake, x86-64 AVX2 / FMA / F16C | 共有・静的 C ABI（`LITTLE_GEMM_STATIC`）とネイティブ C テスト・ベンチマークを備えたネイティブ CPU 行列カーネル（`f32`、`q8`、`t2`、グループ化 MoE、Python 不要）。 |
| [little-vk](https://github.com/stellarie/little-vk) | `little-infer` のサブモジュール（`vulkan/`） | C, CMake, Vulkan 1.3, 34 GLSL / 369 SPIR-V バリアント, Rust（`little-vk`） | ネイティブ Vulkan 1.3 C ホスト、34 本の GLSL コンピュートシェーダー / 369 個の SPIR-V バリアント（FP16 KV キャッシュ付き GQA デコード・プリフィルアテンション、バッチ argmax、複数行 `t2` GEMV を含む）、および依存関係ゼロの Rust クレート（`lion_slim`、`t2_qat_quant`、`LoopCheckpoint`、`vk <-> gemm` `t2` リパッカー、Python 不要）。 |
| [little-ocr](https://github.com/stellarie/little-ocr) | 独立した姉妹リポジトリ | Rust（`native/Cargo.toml`、6 クレート）, オプションの `little_gemm` C FFI | 100% ネイティブかつ Python 不要の Rust 製 汎 CJK・仮名・歴史的文字認識・学習エンジン（10,084 クラス `nano_wide` `q8` でディスク `3.93 MB` / 推論 RAM `3.62 MB`、学習ピーク RAM `74.53 MB`）。 |
| [little-mei](https://github.com/stellarie/little-mei) | 独立した姉妹リポジトリ | Rust（7 クレートワークスペース）, `little-gemm` + `little-vk` C FFI | 常駐 RAM 100 MB 未満のモジュラー 3 値（`t2`/`q8`）特化 `.mei` カートリッジ向け Python 不要 Rust ワークスペース（`mei-core`、`mei-gguf`、`mei-blt`、`mei-distill`、`mei-runtime`、`mei-train`、`mei-bonsai`）。`little-gemm` CPU 推論、`little-vk` Vulkan 1.3 QAT 学習・`Ternary-Bonsai-8B` GPU KV キャッシュ蒸留、および O(1) L1/L2/L3 メモリを備えた約 100M Byte Latent Transformer（`mei-blt`）を統合します。 |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | `little-infer` のサブモジュール（`mimi-chess/`） | Python `>= 3.12`, CPU PyTorch, FastAPI | Looped Transformer（`8.14M` パラメーター、`7` LoRA エキスパート）、ビットボード SWAR NNUE（約 2890 Elo）、および Web UI。 |

## スタックの連携構造

エコシステムは、直接 C FFI とコンパクトなローカルファイルで結ばれた 3 つの明快なレイヤーに分かれています。

1. **ネイティブカーネル。** `little-gemm` は共有・静的 C ABI（`LITTLE_GEMM_STATIC`）とネイティブ C テスト・ベンチマークを備え、CPU 上の `f32`、`q8`、`t2`、およびグループ化 MoE 演算を高速化します。`little-vk` はネイティブ Vulkan 1.3 C ホスト、34 本の GLSL コンピュートシェーダー / 369 個の SPIR-V バリアント（FP16 KV キャッシュ付き GQA デコード・プリフィルアテンション、バッチ argmax、複数行 `t2` GEMV を含む）、および依存関係ゼロの Rust クレート（`lion_slim`、`t2_qat_quant`、`LoopCheckpoint`、`vk <-> gemm` `t2` リパッカー）を提供します。
2. **コアエンジン。** `little-infer` は依存関係ゼロの Rust エンジン（`cargo build --release`）で、`LINF` バイナリチェックポイント、トークン化、学習、およびローカルの OpenAI 互換 HTTP 配信（`127.0.0.1:8092/v1`）を担い、Python・PyTorch なしで両ネイティブサブモジュールを C FFI で直接リンクします。
3. **下流アプリケーション。** `little-ocr` はオプションで実行時検証付きの動的 C FFI 経由で `little_gemm` を読み込み（自動で純粋 Rust にフォールバック）、`little-mei` は `little-gemm` CPU 推論、`little-vk` Vulkan 1.3 QAT 学習・`Ternary-Bonsai-8B` GPU KV キャッシュ蒸留、および O(1) L1/L2/L3 メモリ付きの約 100M `mei-blt` を組み合わせて `.mei` カートリッジを実行し、`mimi-chess` は Looped Transformer チェスエンジンと Web UI を配信します。

### 主なアーティファクト形式

| アーティファクト | 生成元 | 利用元 | 内容 |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | `fp32`・`t2`・`q8` 対応のビジョンバックボーン（`nano`: `230 KB` `t2`、`nano_wide`: `668 KB` `t2` / `1.75 MB` `q8`）。 |
| `.q8pack` | `little-ocr` | `little-ocr` | モジュール別パック（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）に分割可能な分離型 `q8` コサインプロトタイプテーブル（プロトタイプあたり `136 B`）。 |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192 トークンのバイトレベル BPE トークナイザーとフラットな `uint16` またはチャット用トークンシャード。 |
| `*.linf`（`LINF`） | `little-infer` | `little-infer` | Python 不要の Rust 推論・学習向けネイティブ `LINF` バイナリモデルおよびチェックポイント形式。 |
| `.mei` | `little-mei` | `little-mei` | `little-mei` 向けのモジュラーかつ常駐 RAM 100 MB 未満の 3 値（`t2`/`q8`）特化カートリッジ。 |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `depth >= 6` 向けの `MKB1` 16 キングバケット（`H=128`）ビットボード SWAR NNUE 重み。 |

## クイッククローン (｀ω´)ゞ

> (´ ˘ `) このリポジトリはワークスペースインデックス専用です。`.gitignore` で `little-infer/`、`little-ocr/`、`little-mei/` が除外されているため、ルートサブモジュールではなく対象リポジトリを直接クローンしてください。

### 1. コアエンジンをクローン（サブモジュール込み）

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

これにより、`little-infer` とあわせて `gemm/`、`vulkan/`、`mimi-chess/` がチェックアウトされます。

### 2. OCR エンジンを単体でクローン

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

`cd native && cargo build --release -p ocr-cli` でビルドしてください。推論と学習は Python・PyTorch なしで CPU 上でネイティブに動作します。

### 3. チェスサーバーを単体でクローン

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

FastAPI チェスサーバーのみを実行またはデプロイしたい場合に使用してください。

### 4. `little-mei` を単体でクローン

```bash
git clone https://github.com/stellarie/little-mei.git && cd little-mei
```

`cargo build --release` でビルドしてください。Python 不要で常駐 RAM 100 MB 未満のモジュラー 3 値（`.mei`）特化カートリッジを実行できます。

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)

ルート直下の独立した `LICENSE` ファイルはまだコミットされていません。各リンク先リポジトリのライセンス状況をご確認ください。
