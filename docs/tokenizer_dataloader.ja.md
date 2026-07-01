# トークナイザー & データローダー 実装解説資料

本資料は、nanochat の **トークナイザー**（`nanochat/tokenizer.py`）と **事前学習用データローダー**（`nanochat/dataloader.py`）の実装を読み解き、「どういう処理が、どういう流れで行われるか」をまとめたものです。

この 2 つは密接に連携しています。データローダーは内部でトークナイザーを呼び出してテキストをトークン ID 列へ変換し、学習可能なバッチ（テンソル）を組み立てます。全体像は次の通りです。

```
parquet ファイル群 (テキスト)
        │  ①ドキュメント読み込み (dataset.py / dataloader._document_batches)
        ▼
   テキストのバッチ
        │  ②トークン化 (tokenizer.encode, 先頭に BOS を付与)
        ▼
  トークン ID 列 (ドキュメント単位)
        │  ③BOS 整列 Best-Fit パッキング (dataloader)
        ▼
  (inputs, targets) テンソル → GPU へ転送 → 学習ループへ
```

---

## パート 1: トークナイザー (`nanochat/tokenizer.py`)

### 1.1 役割

テキスト（文字列）と、モデルが扱うトークン ID 列（整数の並び）を相互変換します。nanochat は GPT-4 スタイルの **BPE（Byte Pair Encoding）** を採用しています。

実装は 2 種類あります。

| クラス | 用途 | 備考 |
|-------|------|------|
| `HuggingFaceTokenizer` | 学習・推論の両方が可能 | HuggingFace `tokenizers` のラッパー。GPT-2 など既存モデルの読み込みにも対応。 |
| `RustBPETokenizer` | **学習は RustBPE、推論は tiktoken** | nanochat が実際に使う実装（`get_tokenizer()` が返すのはこちら）。学習は自前の `rustbpe`、高速な推論は `tiktoken`。 |

### 1.2 特殊トークン (`SPECIAL_TOKENS`)

会話の構造やツール呼び出しを表現するための特殊トークンが定義されています。

- `<|bos|>`: 全ドキュメントの先頭に置く区切り（Beginning of Sequence）。
- `<|user_start|>` / `<|user_end|>`: ユーザー発話の囲み。
- `<|assistant_start|>` / `<|assistant_end|>`: アシスタント発話の囲み。
- `<|python_start|>` / `<|python_end|>`: アシスタントが Python REPL ツールを呼ぶ部分。
- `<|output_start|>` / `<|output_end|>`: Python の実行結果を返す部分。

`<|bos|>` 以外は主にファインチューニング（SFT）で会話をトークン化する際に使われます。

### 1.3 分割パターン (`SPLIT_PATTERN`)

BPE の前段として、正規表現でテキストを大まかなグループ（単語・数字・記号など）に分割（pre-tokenize）します。GPT-4 の正規表現をベースにしつつ、数字部分を `\p{N}{1,3}` → **`\p{N}{1,2}`** に変更しています。小さな語彙サイズ（32K）では数字にトークンを使いすぎるのを避けるためで、「2 桁が最適」と検証済みとのことです。

### 1.4 学習の流れ（`RustBPETokenizer.train_from_iterator`）

`scripts/tok_train.py` から呼び出される学習フロー:

1. **テキストイテレータの準備**（`tok_train.py` 側）
   - parquet からドキュメントを 1 つずつ取り出す。
   - 各ドキュメントを `doc_cap`（既定 1 万文字）で打ち切る。
   - 累計 `max_chars`（既定 20 億文字）に達したら終了。
2. **BPE 学習**（`rustbpe`）
   - 語彙サイズは「指定値 − 特殊トークン数」で学習（特殊トークンは学習対象に含めず後から挿入）。
   - `SPLIT_PATTERN` を使って学習。
3. **tiktoken エンコーディングの構築**（推論用）
   - 学習で得た `mergeable_ranks`（トークンのバイト列 → マージ優先順位）を取得。
   - その後ろに特殊トークンの ID を割り当て、`tiktoken.Encoding` を構築。
4. **保存**（`tok_train.py` 側）
   - `tokenizer.pkl`（エンコーディング本体）を保存。
   - さらに **`token_bytes.pt`** を生成・保存。これは「各トークン ID が何バイトに相当するか」の対応表で、特殊トークンは 0 とする。BPB（bits per byte）評価で語彙サイズに依存しない損失を計算するために使う。

### 1.5 推論（エンコード / デコード）

- `encode(text, prepend=None, append=None)`: 文字列または文字列リストをトークン ID 列に変換。`prepend`/`append` で BOS などの特殊トークンを前後に付与できる。リスト入力時は `num_threads`（既定 8）で並列エンコード。
- `decode(ids)`: トークン ID 列を文字列に戻す。
- `encode_special`, `get_bos_token_id` などのヘルパも提供。

### 1.6 会話のレンダリング（`render_conversation`）

SFT で会話（`messages` の配列）を「トークン ID 列 + マスク」に変換する要の処理です。

- **マスク**（`mask`）は同じ長さの配列で、**アシスタントが学習すべきトークンは 1、それ以外は 0**。これにより「アシスタントの応答部分だけを損失計算の対象にする」ことができます。
- 先頭が system メッセージの場合は、次の user メッセージに結合する処理を行う。
- メッセージは user → assistant → user … の交互であることを検証。
- user 発話は `<|user_start|>…<|user_end|>` で囲み、すべて mask=0。
- assistant 発話は `<|assistant_start|>…<|assistant_end|>` で囲み、本文は mask=1。
  - 本文が「パーツのリスト」の場合、`text` はそのまま、`python`（ツール呼び出し）は `<|python_start|>…<|python_end|>` で囲み mask=1、`python_output`（実行結果）は `<|output_start|>…<|output_end|>` で囲むが **mask=0**（Python から来る出力なので学習対象外）。
- 最後に `max_tokens`（既定 2048）で打ち切り（OOM 防止）。

関連ヘルパ:
- `render_for_completion`: 強化学習（RL）用。最後のアシスタントメッセージを取り除き、末尾に `<|assistant_start|>` を付けて「これから応答を生成させる」状態にする（マスクは返さない）。
- `visualize_tokenization`: デバッグ用にトークン化結果を色付き（学習対象=緑、対象外=赤）で可視化。

---

## パート 2: データローダー (`nanochat/dataloader.py`)

### 2.1 役割

事前学習（`scripts/base_train.py`）向けに、parquet のテキストを読み込み → トークン化 → 学習用のバッチテンソル `(inputs, targets)` に整形して供給する、分散対応の無限イテレータです。

### 2.2 設計方針: 「BOS 整列 Best-Fit（最良適合）クロップ」

各行（1 サンプル）が必ず **BOS トークンから始まる** ように、複数ドキュメントを 1 行に詰め込みます。

- **パディングなし・利用率 100%**（すべてのトークンが学習対象になる）。
- 代償として、`T=2048` では **約 35% のトークンがクロップ（切り捨て）** で失われる。
- 利点: すべてのトークンが同じ行内の BOS を参照でき、ドキュメントの文脈を最初から見られるため、「文脈のつながらない紛らわしいトークン」が減る。
- データが極端に少なく、かつドキュメントが長い場合は旧来の単純なローダーへのフォールバックも案内されている。

### 2.3 ドキュメント供給の流れ（`_document_batches`）

parquet からテキストのバッチを無限に取り出すジェネレータ。

1. `list_parquet_files()` で parquet の一覧を取得。
   - `split="train"` は末尾以外のファイル、`split="val"` は末尾のファイルのみを使用。
2. **DDP（分散データ並列）シャーディング**: row group を `ddp_rank` 起点、`ddp_world_size` 刻みで読み進めることで、各 GPU プロセスが重複なく別々のデータを担当。
3. 各 yield は `(text_batch, (pq_idx, rg_idx, epoch))`。インデックスは再開（resume）位置の追跡、`epoch` はデータセットを何周したかを表す。
4. 全ファイルを読み終えると `epoch` を増やして無限にループ。
5. **再開（resume）対応**: 保存された `pq_idx` / `rg_idx` / `epoch` から途中再開でき、再開時は 1 つ進めて同じデータの重複を避ける。

### 2.4 バッチ組み立ての流れ（`tokenizing_distributed_data_loader_with_state_bos_bestfit`）

引数の主なもの: `tokenizer`, `B`（バッチサイズ）, `T`（系列長）, `split`, `buffer_size`（ドキュメントバッファのサイズ、既定 1000）。

**行の容量**は `row_capacity = T + 1`（入力とターゲットを 1 つずらして作るため +1）。

**バッファの補充**（`refill_buffer`）:
- `_document_batches` からテキストバッチを取得し、`tokenizer.encode(..., prepend=bos_token)` で **先頭に BOS を付けて** トークン化し、`doc_buffer` に貯める。

**Best-Fit パッキング**（各行を作るループ、行内の位置 `pos` を進めていく）:
1. バッファ内のドキュメント数が `buffer_size` を下回っていれば補充。
2. 残り容量 `remaining = row_capacity - pos` を計算。
3. バッファの中から「**残り容量に収まる最大のドキュメント**」を探して詰める（best-fit）。
4. 3 を、収まるドキュメントが無くなるまで繰り返す。
5. どれも収まらなければ、**バッファ内で最短のドキュメントをクロップ**して残り容量を隙間なく埋める（無駄を最小化しつつ利用率 100% を維持）。

**テンソル化と GPU 転送**（性能最適化）:
- バッファは 1 度だけ事前確保。レイアウトは `[inputs (B*T) | targets (B*T)]` の連続領域。
- 各行 `row_buffer`（形状 `(B, T+1)`）を作り、
  - `inputs = row_buffer[:, :-1]`（1 つ手前まで）
  - `targets = row_buffer[:, 1:]`（1 つ先へシフト）
  として「次トークン予測」の教師データを構成。
- pin メモリの CPU バッファへコピー後、**1 回の HtoD 転送**（`non_blocking`）で GPU バッファへ送る。
- `(inputs, targets, state_dict)` を yield。`state_dict` は再開用の位置情報。

**補助関数**: `tokenizing_distributed_data_loader_bos_bestfit` は上記から `state_dict` を省いて `(inputs, targets)` だけを yield する薄いラッパー。

---

## まとめ: 2 つの連携フロー（事前学習時）

1. データローダーが parquet からテキストのバッチを DDP シャーディングしつつ取り出す（`_document_batches`）。
2. 取り出したテキストを **トークナイザー**で BOS 付きトークン ID 列に変換し、`doc_buffer` に蓄積。
3. Best-Fit アルゴリズムで、各行が BOS から始まるようドキュメントを詰め、収まらない分はクロップして `T+1` 長の行を作る。
4. 1 つずらして `inputs` / `targets` を構成し、pin メモリ経由で 1 回の転送で GPU へ。
5. 学習ループが `(inputs, targets)` を受け取り、次トークン予測で学習。
6. 評価時は、`token_bytes.pt`（トークナイザー学習時に生成）を使って、語彙サイズに依存しない **BPB** を計算する。

トークナイザーは「テキスト⇄トークン」の変換と会話・マスクのレンダリングを担い、データローダーはそれを大量・分散・高効率に回して学習可能なテンソルへ落とし込む、という分担になっています。
