# nanochat 主要フォルダ・ファイル解説資料

本資料は、nanochat リポジトリの主要な 3 つのフォルダ **`nanochat/`**、**`scripts/`**、**`tasks/`** について、それぞれの役割と、格納されている各ファイルが担う処理をまとめたものです。

- **`nanochat/`**: モデル本体・学習/推論の中核ロジックを提供する「ライブラリ層」。
- **`scripts/`**: `nanochat/` のライブラリを組み合わせて実際に「学習・評価・対話」を実行する「エントリポイント層」。
- **`tasks/`**: 評価や SFT で用いる各種データセット/タスクを共通インターフェースで抽象化する「タスク層」。

全体の依存関係のイメージ:

```
scripts/  ──使う──▶  nanochat/  (モデル・最適化・推論エンジン等)
   │
   └────使う──▶  tasks/     (データセット・評価タスク)
```

---

## 1. `nanochat/` — コアライブラリ

モデルの定義、最適化アルゴリズム、トークナイザ、データ読み込み、推論エンジン、評価ロジックなど、LLM を扱うための中核部品が集約されています。

| ファイル | 役割 |
|---------|------|
| `__init__.py` | 空ファイル。ディレクトリを Python パッケージとして認識させるためのもの。 |
| `gpt.py` | GPT トランスフォーマー本体（`nn.Module`）。RoPE（回転位置埋め込み）、QK 正規化、relu² MLP、GQA（Grouped-Query Attention）、スライディングウィンドウ注意、Flash Attention 連携などを実装。`GPTConfig` でモデル構成を定義。 |
| `optim.py` | AdamW と Muon を組み合わせたハイブリッド最適化器。行列パラメータは Muon、埋め込み・スカラーは AdamW に振り分ける。単一 GPU 用 `MuonAdamW` と分散用 `DistMuonAdamW` を提供。fused AdamW カーネルを含む。 |
| `common.py` | 各種共通ユーティリティ。計算 dtype（`COMPUTE_DTYPE`）の自動検出、分散（DDP）初期化、ロギング（色付き）、ベースディレクトリ管理などの生活の質向上系関数。 |
| `tokenizer.py` | GPT-4 スタイルの BPE トークナイザ。学習・推論両対応の HuggingFace 実装と、学習用 RustBPE ＋ 推論用 tiktoken の自前実装を提供。BOS や会話用の特殊トークンを定義。 |
| `dataset.py` | 事前学習データ（parquet ファイル群）のダウンロード・読み込みユーティリティ。ClimbMix-400B データセットをオンデマンドで取得。`list_parquet_files` などを提供。 |
| `dataloader.py` | 事前学習用の分散データローダー。「BOS 整列 best-fit」方式で、各行が必ず BOS トークンから始まるようにドキュメントをパッキングし、パディングなしで高い利用率を実現。 |
| `engine.py` | 効率的な推論エンジン。KV キャッシュを用いてトークン列を入力に次トークンを生成する。電卓（calculator）などのツール実行補助も含む。トークン化には関知せず、純粋にトークン ID 列を扱う。 |
| `gpt.py` / `flash_attention.py` | `flash_attention.py`: Flash Attention の統一インターフェース。Hopper（sm90）GPU では FA3 を、それ以外（Blackwell/MPS/CPU 等）では PyTorch SDPA へ自動フォールバックする、FA3 API 互換のドロップインモジュール。 |
| `fp8.py` | 最小限の FP8 学習実装（テンソル単位の動的スケーリングのみ）。torchao の `Float8Linear`（約 2000 行）を約 150 行で置き換える軽量版。`torch._scaled_mm` を直接利用。 |
| `checkpoint_manager.py` | モデル/最適化器/学習状態のチェックポイントの保存・読み込み。古いチェックポイントに欠けている新しい設定キーやパラメータのデフォルト値を補完する互換パッチ処理も含む。 |
| `core_eval.py` | DCLM 論文で定義される CORE 指標の評価。多肢選択・スキーマ問題などの ICL（文脈内学習）タスクのプロンプト描画と正解率計算を行う。 |
| `loss_eval.py` | ベースモデル評価用の関数群。損失そのものではなく、語彙サイズに依存しない指標である BPB（bits per byte）を計算する `evaluate_bpb` を提供。 |
| `execution.py` | LLM が生成した Python コードを安全寄りに実行するためのサンドボックス。別プロセス実行・タイムアウト・メモリ制限・危険関数の無効化などを行う（OpenAI HumanEval のコードを改変）。完全なセキュリティサンドボックスではない点に注意。 |
| `report.py` | 学習レポートカード（report）を生成するためのユーティリティ。git 情報、ハードウェア情報などを収集してまとめる。 |
| `logo.svg` / `ui.html` | フロントエンド関連の静的アセット。`ui.html` は nanochat のチャット Web UI（HTML/CSS/JS）、`logo.svg` はロゴ画像。 |

---

## 2. `scripts/` — 実行エントリポイント

`nanochat/` のライブラリを利用して、学習・評価・対話などの実タスクを実行するスクリプト群です。多くは単一 GPU（`python -m scripts.xxx`）でも分散（`torchrun ... -m scripts.xxx`）でも動作します。

処理の大まかな流れ（パイプライン）:

```
tok_train → base_train → base_eval → chat_sft → chat_eval → (chat_rl) → chat_cli / chat_web
（トークナイザ学習 → 事前学習 → ベース評価 → SFT → チャット評価 → 強化学習 → 対話）
```

| ファイル | 役割 |
|---------|------|
| `tok_train.py` | 自前の BPE トークナイザ（GPT-4 スタイル）を学習する。`--vocab-size`（既定 32768）などを指定。 |
| `tok_eval.py` | 学習済みトークナイザの圧縮率（compression ratio）を評価する。英語・韓国語など複数言語のサンプルテキストで検証。 |
| `base_train.py` | ベースモデル（事前学習モデル）を学習するメインスクリプト。`--depth` を中心にハイパーパラメータが自動決定される。wandb ログ、勾配累積、混合精度などに対応。 |
| `base_eval.py` | ベースモデルの統合評価スクリプト。`--eval core,bpb,sample` の 3 モード（CORE 指標／BPB／サンプル生成）に対応。nanochat モデルや HuggingFace モデル（GPT-2 等）を評価可能。 |
| `chat_sft.py` | ベースモデルを教師ありファインチューニング（SFT）してチャットモデルにする。SmolTalk・MMLU・GSM8K などのタスク混合で学習。 |
| `chat_rl.py` | GSM8K を対象とした強化学習（簡略化した「GRPO」）。KL 正則化やクリップを省き、実質的に REINFORCE に近い形にしている。 |
| `chat_eval.py` | チャットモデルの評価。ARC・MMLU・GSM8K・HumanEval・SpellingBee などのタスクで、生成型・多肢選択型の評価を実行。汎用ロジックはここ、タスク固有ロジックは `tasks/` 側に分離。 |
| `chat_cli.py` | チャットモデルとコマンドライン（CLI）で対話する。単一 GPU 前提。温度・top-k などの生成パラメータを指定可能。 |
| `chat_web.py` | チャットモデルと Web UI で対話するための FastAPI サーバ。UI と API を単一インスタンスで提供し、複数 GPU へデータ並列でリクエストを分散。乱用防止（メッセージ長・件数制限等）も実装。 |

---

## 3. `tasks/` — データセット/タスク抽象化

評価や SFT で用いる各種データセットを、共通の `Task` インターフェースで扱えるように抽象化したモジュール群です。各タスクは「会話のデータセット＋メタデータ＋評価基準」として表現されます。

| ファイル | 役割 |
|---------|------|
| `common.py` | すべてのタスクの基底クラス `Task` を定義。データセットの軽量なスライス（start/stop/step）を可能にする。複数タスクの合成 `TaskMixture`／連結 `TaskSequence`、多肢選択の描画 `render_mc` なども提供。 |
| `arc.py` | Allen AI の ARC データセット（多肢選択式の科学問題）。`ARC-Easy` と `ARC-Challenge` に対応。 |
| `mmlu.py` | MMLU データセット（幅広いトピックの多肢選択式問題）。`abstract_algebra` から `world_religions` まで多数のサブジェクトを含む。 |
| `gsm8k.py` | GSM8K（小学校レベルの算数の文章題）。`<< >>` タグ内のツール呼び出しを含む解答形式。RL や評価で使用。 |
| `humaneval.py` | HumanEval（Python コーディングのベンチマーク。名称に反して人間とは無関係）。`nanochat/execution.py` のサンドボックスで生成コードを実行して正誤判定。 |
| `smoltalk.py` | HuggingFace の SmolTalk（汎用の会話データセット）。小規模モデル向けの "smol" 版を使用。SFT の主要データ源。 |
| `spellingbee.py` | スペリング・文字数え能力を鍛えるためのタスク。「strawberry に r はいくつ？」のような問題を、手動カウントと Python の併用で解かせる。`SpellingBee`（文字カウント）と `SimpleSpelling`（単語のスペリング）の 2 タスクを含む。 |
| `customjson.py` | 任意の JSONL ファイルから会話を読み込んで `Task` 化する `CustomJSON`。各行が `{"role":..., "content":...}` のメッセージ配列。独自データでの SFT に利用。 |

---

## まとめ

- **`nanochat/`** はモデル・最適化・トークナイザ・推論エンジン・評価などの「部品」を提供する中核ライブラリ層。
- **`scripts/`** はそれらを組み合わせ、トークナイザ学習 → 事前学習 → 評価 → SFT → 強化学習 → 対話という一連のパイプラインを実行するエントリポイント層。
- **`tasks/`** は評価・学習で使うデータセットを共通の `Task` インターフェースで抽象化するタスク層。

「複雑さのダイヤルは `--depth` ただ 1 つ」という設計思想のもと、これらが最小限かつ可読性の高い形で連携し、単一 GPU ノードで GPT-2 相当のモデルを学習・対話できるようになっています。
