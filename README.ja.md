<div align="center">

# ♡ little-stack ♡

**CPU・Vulkan 向けの軽量な 3 値演算カーネル、小型 LLM エンジン、および下流アプリケーション~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-stack` (≧∀≦)

</div>

## これは何ですか？

`little-stack` は、軽量な推論・学習・アプリケーション用リポジトリ群をまとめた総合インデックスです。

次の 2 つのレイヤーをひとつにまとめています。

- **コアエンジンとネイティブカーネル（`little-infer`、`little-gemm`、`little-vk`）。** x86-64 AVX2 および Vulkan 1.3 カーネルに支えられた、PyTorch による事前学習・SFT・ローカル HTTP 配信を提供します。
- **下流アプリケーション（`little-ocr`、`mimi-chess`）。** 1 MB 未満の汎 CJK 文字認識エンジンと、ブラウザ UI 付きの Looped Transformer チェスサーバーを含みます。

以下のリポジトリから目的のものを選んで直接クローンし、各 README に沿ってビルドまたは実行してください ♡

<p align="center"><img src="docs/stack.ja.png" alt="little-stack のアーキテクチャ図。上部に下流アプリケーションの little-ocr と mimi-chess、中央にローカルアーティファクトファイルの .locr、.q8pack、tokenizer.json と *.bin、model.pt、mimi_nnue.bin、その下にコアエンジンの little-infer、最下部にネイティブカーネルサブモジュールの little-gemm と little-vk を配置しています。" width="860"></p>

## リポジトリ一覧

| リポジトリ | 関係 | スタック / バックエンド | 役割 |
| :--- | :--- | :--- | :--- |
| [little-infer](https://github.com/stellarie/little-infer) | コアリポジトリ | Python 3.12, PyTorch, `uv` | 小型デコーダーモデル（`F`、`T`、`M`、`MINI`）の学習および OpenAI 互換 API（`127.0.0.1:8092/v1`）での配信。 |
| [little-gemm](https://github.com/stellarie/little-gemm) | `little-infer` のサブモジュール（`gemm/`） | C, CMake, x86-64 AVX2 / FMA / F16C | `ctypes` 経由で Python に公開される CPU 行列カーネル（`f32`、`q8`、`t2`、グループ化 MoE）。 |
| [little-vk](https://github.com/stellarie/little-vk) | `little-infer` のサブモジュール（`vulkan/`） | C, CMake, Vulkan 1.3, SPIR-V | GPU コンピュート推論カーネルおよびデバイス常駐型学習ステップ（`vkstep`）。 |
| [little-ocr](https://github.com/stellarie/little-ocr) | 独立した姉妹リポジトリ | Python `>= 3.11`, NumPy, オプションの `little_gemm` | 単一文字の汎 CJK・仮名・歴史的文字認識エンジン（ディスク `925.8 KB`、RAM `0.99 MB`、推論時 PyTorch 不要）。 |
| [mimi-chess](https://github.com/stellarie/mimi-chess) | `little-infer` のサブモジュール（`mimi-chess/`） | Python `>= 3.12`, CPU PyTorch, FastAPI | Looped Transformer（`8.14M` パラメーター、`7` LoRA エキスパート）、ビットボード SWAR NNUE（約 2890 Elo）、および Web UI。 |

## スタックの連携構造

エコシステムは、`ctypes` FFI とコンパクトなローカルファイルで結ばれた 3 つの明快なレイヤーに分かれています。

1. **ネイティブカーネル。** `little-gemm` が CPU 上の `f32`、`q8`、`t2`、およびグループ化 MoE 演算を高速化し、`little-vk` が Vulkan 1.3 推論と `vkstep` 学習を実行します。
2. **コアエンジン。** `little-infer` がデータ前処理、BPE トークン化、事前学習、SFT、ローカル配信を担い、`ctypes` 経由で両ネイティブサブモジュールを呼び出します。
3. **下流アプリケーション。** `little-ocr` はオプションで `little_t2_gemm` と `little_q8_gemv` を再利用し（自動で NumPy にフォールバック）、`mimi-chess` は `little-infer` で学習した Looped Transformer を配信します。

### 主なアーティファクト形式

| アーティファクト | 生成元 | 利用元 | 内容 |
| :--- | :--- | :--- | :--- |
| `.locr` | `little-ocr` | `little-ocr` | `v2 Nano` 3 値ビジョンバックボーン（3,200 クラス実行時 `235.5 KB`）。 |
| `.q8pack` | `little-ocr` | `little-ocr` | 分離型 `q8` コサインプロトタイプテーブル（プロトタイプあたり `136 B`、3,200 クラス実行時 `690.3 KB`）。 |
| `tokenizer.json` / `*.bin` | `little-infer` | `little-infer` | 8,192 トークンのバイトレベル BPE トークナイザーとフラットな `uint16` またはチャット用トークンシャード。 |
| `model.pt` | `little-infer` | `little-infer`, `mimi-chess` | 事前学習または SFT 中に保存される PyTorch モデルチェックポイント。 |
| `mimi_nnue.bin` | `mimi-chess` | `mimi-chess` | `depth >= 6` 向けの `MKB1` 16 キングバケット（`H=128`）ビットボード SWAR NNUE 重み。 |

## クイッククローン (｀ω´)ゞ

> (´ ˘ `) このリポジトリはワークスペースインデックス専用です。`.gitignore` で `little-infer/` と `little-ocr/` が除外されているため、ルートサブモジュールではなく対象リポジトリを直接クローンしてください。

### 1. コアエンジンをクローン（サブモジュール込み）

```bash
git clone --recursive https://github.com/stellarie/little-infer.git && cd little-infer
```

これにより、`little-infer` とあわせて `gemm/`、`vulkan/`、`mimi-chess/` がチェックアウトされます。

### 2. OCR エンジンを単体でクローン

```bash
git clone https://github.com/stellarie/little-ocr.git && cd little-ocr
```

`little-ocr` の README に従って依存関係をインストールしてください。推論は PyTorch なしで CPU 上で動作します。

### 3. チェスサーバーを単体でクローン

```bash
git clone https://github.com/stellarie/mimi-chess.git && cd mimi-chess
```

FastAPI チェスサーバーのみを実行またはデプロイしたい場合に使用してください。

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)

ルート直下の独立した `LICENSE` ファイルはまだコミットされていません。各リンク先リポジトリのライセンス状況をご確認ください。
