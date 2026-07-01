# nanochat

[English version](README.md)

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochat は、LLM を学習するための最もシンプルな実験用ハーネスです。単一の GPU ノードで動作するように設計されており、コードは最小限で改造しやすく、トークン化、事前学習、ファインチューニング、評価、推論、そしてチャット UI まで、LLM の主要な各段階をすべてカバーしています。例えば、2019 年には学習に約 $43,000 かかった GPT-2 相当の能力を持つ LLM を、わずか $48（8XH100 GPU ノードで約 2 時間）で自分自身で学習し、使い慣れた ChatGPT ライクな Web UI で対話することができます。スポットインスタンスを使えば、総コストは ~$15 程度にまで抑えられます。より一般的には、nanochat は `--depth`（GPT トランスフォーマーモデルの層数）という 1 つの複雑さのダイヤルを設定するだけで、計算最適なモデルのミニシリーズ全体を学習できるよう、箱から出してすぐに使える形で構成されています（GPT-2 相当の能力はおおよそ depth 26 で得られます）。その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰、…）は、最適な形で自動的に計算されます。

このリポジトリに関する質問については、Devin/Cognition の [DeepWiki](https://deepwiki.com/karpathy/nanochat) を使ってリポジトリについて質問するか、[Discussions タブ](https://github.com/karpathy/nanochat/discussions)を利用するか、Discord の [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) チャンネルに立ち寄ることをおすすめします。

## Time-to-GPT-2 リーダーボード

現在、開発の主眼は最も多くの計算量を要する事前学習ステージのチューニングに置かれています。modded-nanogpt リポジトリに触発され、また進捗とコミュニティの協力を促すために、nanochat は「GPT-2 スピードラン」のリーダーボードを維持しています。これは、DCLM CORE スコアで測定される GPT-2 グレードの能力に到達するまで nanochat モデルを学習するのに要する実時間（ウォールクロックタイム）です。[runs/speedrun.sh](runs/speedrun.sh) スクリプトは、GPT-2 グレードのモデルを学習して対話するための基準となる方法を常に反映しています。現在のリーダーボードは以下の通りです。

| # | time | val_bpb | CORE | Description | Date | Commit | Contributors |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 hours | - | 0.2565 | Original OpenAI GPT-2 checkpoint | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 baseline, slightly overtrained | Jan 29 2026 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 slightly undertrained **+fp8** | Feb 2 2026 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | bump total batch size to 1M tokens | Feb 5 2026 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | change dataset to NVIDIA ClimbMix | Mar 4 2026 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [round 1](https://x.com/karpathy/status/2031135152349524125) | Mar 9 2026 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch round 2 | Mar 14 2026 | a825e63 | @karpathy |

私たちが最も重視する指標は「time to GPT-2」、すなわち 8XH100 GPU ノード上で GPT-2 (1.6B) の CORE 指標を上回るために必要な実時間です。GPT-2 の CORE スコアは 0.256525 です。2019 年には GPT-2 の学習に約 $43,000 かかっていたことを考えると、7 年間にわたるスタック全体の多くの進歩のおかげで、今ではこれほど高速に、しかも $100 を大きく下回るコストで実現できるのは驚くべきことです（例えば、現在の ~$3/GPU/時間で計算すると、8XH100 ノードは ~$24/時間なので、2 時間で ~$48 になります）。

リーダーボードの解釈方法や貢献方法に関する詳しいドキュメントは [dev/LEADERBOARD.md](dev/LEADERBOARD.md) を参照してください。

## はじめに

### セットアップ

nanochat は依存関係の管理に [uv](https://docs.astral.sh/uv/) を使用します。インストールするには:

```bash
uv sync --extra gpu    # Use for CUDA (A100/H100/etc.)
uv sync --extra cpu    # (or) Use for CPU-only / MPS
source .venv/bin/activate
```

開発用（pytest、matplotlib、ipykernel、transformers などを追加）:

```bash
uv sync --extra gpu --group dev
```

### GPT-2 を再現して対話する

最も楽しめるのは、自分自身の GPT-2 を学習して対話することです。そのための一連のパイプラインはすべて単一のファイル [runs/speedrun.sh](runs/speedrun.sh) に収められており、8XH100 GPU ノード上で実行するように設計されています。お好みのプロバイダで新しい 8XH100 GPU ボックスを起動し（例えば私は [Lambda](https://lambda.ai/service/gpu-cloud) を使っていて気に入っています）、学習スクリプトを実行してください:

```bash
bash runs/speedrun.sh
```

これは実行に約 3 時間かかるため、screen セッション内で行うとよいでしょう。完了したら、ChatGPT ライクな Web UI を通じて対話できます。ローカルの uv 仮想環境が有効になっていることを再度確認し（`source .venv/bin/activate` を実行）、以下でサーブします:

```bash
python -m scripts.chat_web
```

そして表示された URL にアクセスします。正しくアクセスするようにしてください。例えば Lambda では、使用しているノードのパブリック IP の後にポートを付けます。例えば [http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/) のようになります。あとは、普段 ChatGPT と話すように、あなたの LLM と対話しましょう！物語や詩を書かせてみてください。あなたが誰かを尋ねてハルシネーションを見てみましょう。なぜ空は青いのか尋ねてみてください。あるいはなぜ緑なのか。このスピードランは 4e19 FLOPs の能力を持つモデルなので、幼稚園児と話しているような感じです :)。

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

いくつか追加のメモ:

- このコードは Ampere 8XA100 GPU ノードでも問題なく動作しますが、少し遅くなります。
- すべてのコードは `torchrun` を省略すれば単一の GPU でも問題なく動作し、ほぼ同一の結果を生成します（コードは自動的に勾配累積に切り替わります）が、8 倍の時間を待つ必要があります。
- GPU のメモリが 80GB 未満の場合、一部のハイパーパラメータを調整しないと OOM / VRAM 不足になります。スクリプト内の `--device-batch-size` を探し、収まるまで減らしてください。例えば 32（デフォルト）から 16、8、4、2、あるいは 1 まで。それ以下にする場合は、もう少し内容を理解して、より工夫する必要があります。
- コードのほとんどはかなり素直な PyTorch なので、PyTorch をサポートするものであれば何でも（xpu、mps など）動作するはずですが、私自身がこれらのコードパスをすべて動かして確認したわけではないので、荒削りな部分があるかもしれません。

## リサーチ

あなたが研究者で nanochat の改善に協力したい場合、注目すべき 2 つのスクリプトは [runs/scaling_laws.sh](runs/scaling_laws.sh) と [runs/miniseries.sh](runs/miniseries.sh) です。関連するドキュメントは [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) を参照してください。素早い実験（~5 分の事前学習実行）には、12 層モデル（GPT-1 サイズ）を学習するのが私のお気に入りのスケールです。例えば次のようにします:

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これは wandb（実行名 "d12"）を使用し、CORE 指標を最終ステップでのみ実行し、中間チェックポイントのサンプリングや保存を行いません。私はコードの何かを変更し、d12（または d16 など）を再実行して、それが効果があったかどうかを反復ループで確認するのが好きです。ある実行が効果があるかどうかを見るために、私は以下の wandb プロットをモニタリングするのが好きです:

1. `val_bpb`（語彙サイズに依存しない bits per byte 単位での検証損失）を `step`、`total_training_time`、`total_training_flops` の関数として。
2. `core_metric`（DCLM CORE スコア）
3. VRAM 使用率、`train/mfu`（Model FLOPS 使用率）、`train/tok_per_sec`（学習スループット）

例は[こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044)を参照してください。

重要な点は、nanochat が 1 つの複雑さのダイヤル、すなわちトランスフォーマーの深さ（depth）を中心に記述・構成されていることです。この単一の整数によって、その他すべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰、…）が自動的に決定され、学習されるモデルが計算最適になります。この考え方は、ユーザーがこれらを一切考えたり設定したりする必要がなく、単に `--depth` を使ってより小さいまたはより大きいモデルを求めるだけで、すべてが「ちゃんと動く」というものです。深さをスイープすることで、さまざまなサイズの計算最適なモデルからなる nanochat ミニシリーズが得られます。GPT-2 相当の能力を持つモデル（現在最も関心が高いもの）は、現在のコードではおおよそ d24〜d26 の範囲に位置します。ただし、リポジトリへの変更候補は、すべての depth の設定で機能するほど原理的なものでなければなりません。

## CPU / MPS で実行する

スクリプト [runs/runcpu.sh](runs/runcpu.sh) は、CPU や Apple Silicon 上で実行する非常にシンプルな例を示しています。学習される LLM を大幅に縮小し、数十分程度の妥当な時間内で学習が収まるようにしています。この方法では強力な結果は得られません。

## 精度 / dtype

nanochat は `torch.amp.autocast` を使用しません。その代わり、精度は単一のグローバルな `COMPUTE_DTYPE`（`nanochat/common.py` で定義）を通じて明示的に管理されます。デフォルトでは、これはお使いのハードウェアに基づいて自動検出されます:

| Hardware | Default dtype | Why |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | Native bf16 tensor cores |
| CUDA SM < 80 (V100, T4, ...) | `float32` | No bf16; fp16 available via `NANOCHAT_DTYPE=float16` (uses GradScaler) |
| CPU / MPS | `float32` | No reduced-precision tensor cores |

`NANOCHAT_DTYPE` 環境変数を使ってデフォルトを上書きできます:

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # force fp32
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # force bf16
```

仕組み: モデルの重みは fp32 で保存されますが（オプティマイザの精度のため）、私たちのカスタム `Linear` レイヤーがフォワードパス中にそれらを `COMPUTE_DTYPE` にキャストします。埋め込み（embeddings）はメモリを節約するために直接 `COMPUTE_DTYPE` で保存されます。これにより、autocast と同じ混合精度の利点が得られると同時に、どの部分をどの精度で実行するかを完全に明示的に制御できます。

注意: `float16` での学習は、勾配のアンダーフローを防ぐために `base_train.py` で `GradScaler` を自動的に有効にします。SFT もこれをサポートしていますが、RL は現在サポートしていません。fp16 での推論はどこでも問題なく動作します。

## ガイド

役立つ情報が含まれているかもしれないガイドをいくつか公開しています。新しいものから古いものの順に:

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) は最初の nanochat モデルミニシリーズについて記録しています。
- nanochat に新しい能力を追加するには、[Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164) を参照してください。
- nanochat をカスタマイズするには、Discussions の [Guide: infusing identity to your nanochat](https://github.com/karpathy/nanochat/discussions/139) を参照してください。これは、合成データ生成とそのデータを SFT ステージに混ぜ込むことで、nanochat の個性をチューニングする方法を説明しています。
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) は nanochat を紹介した投稿ですが、現在では一部が古い情報を含んでおり、モデルも現在の master よりずっと古い（結果も劣る）ものです。

## ファイル構成

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # アイデンティティ用の合成データの例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py # 事前学習データシャードの生成
├── nanochat
│   ├── __init__.py                 # 空
│   ├── checkpoint_manager.py       # モデルチェックポイントの保存/読み込み
│   ├── common.py                   # 各種の小さなユーティリティ、生活の質向上
│   ├── core_eval.py                # ベースモデルの CORE スコアを評価（DCLM 論文）
│   ├── dataloader.py               # トークン化する分散データローダー
│   ├── dataset.py                  # 事前学習データのダウンロード/読み込みユーティリティ
│   ├── engine.py                   # KV キャッシュを用いた効率的なモデル推論
│   ├── execution.py                # LLM がツールとして Python コードを実行できるようにする
│   ├── gpt.py                      # GPT nn.Module トランスフォーマー
│   ├── logo.svg
│   ├── loss_eval.py                # bits per byte を評価（損失の代わりに）
│   ├── optim.py                    # AdamW + Muon オプティマイザ、1GPU および分散対応
│   ├── report.py                   # nanochat レポート作成用のユーティリティ
│   ├── tokenizer.py                # GPT-4 スタイルの BPE トークナイザラッパー
│   └── ui.html                     # nanochat フロントエンド用の HTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPS での実行方法の小さな例
│   ├── scaling_laws.sh             # スケーリング則の実験
│   └── speedrun.sh                 # ~$100 の nanochat d20 を学習
├── scripts
│   ├── base_eval.py                # ベースモデル: CORE スコア、bits per byte、サンプル
│   ├── base_train.py               # ベースモデル: 学習
│   ├── chat_cli.py                 # チャットモデル: CLI で対話
│   ├── chat_eval.py                # チャットモデル: タスクの評価
│   ├── chat_rl.py                  # チャットモデル: 強化学習
│   ├── chat_sft.py                 # チャットモデル: SFT の学習
│   ├── chat_web.py                 # チャットモデル: WebUI で対話
│   ├── tok_eval.py                 # トークナイザ: 圧縮率の評価
│   └── tok_train.py                # トークナイザ: 学習
├── tasks
│   ├── arc.py                      # 多肢選択式の科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意の jsonl 会話から Task を作成
│   ├── gsm8k.py                    # 8K 件の小学校算数問題
│   ├── humaneval.py                # 名称は誤解を招くが、シンプルな Python コーディングタスク
│   ├── mmlu.py                     # 幅広いトピックの多肢選択式問題
│   ├── smoltalk.py                 # HF の SmolTalk を集約したデータセット
│   └── spellingbee.py              # モデルにスペリング/文字数え を教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

## コントリビューション

nanochat の目標は、$1000 未満の予算でエンドツーエンドに扱えるマイクロモデルの最先端を向上させることです。アクセシビリティとは、全体的なコストだけでなく、認知的な複雑さにも関わります。nanochat は網羅的に設定可能な LLM「フレームワーク」ではありません。巨大な設定オブジェクトも、モデルファクトリも、if-then-else の怪物もコードベースには存在しません。これは、開始から終了まで実行して対話可能な ChatGPT モデルを生成するように設計された、単一で一貫性があり、最小限で、可読性が高く、改造しやすく、最大限にフォークしやすい「強力なベースライン」コードベースです。現在、個人的に最も興味深いのは GPT-2 に到達するまでの遅延を短縮すること（すなわち CORE スコアを 0.256525 以上にすること）です。現在これには約 3 時間かかりますが、事前学習ステージを改善することでさらに短縮できます。

現在の AI ポリシー: 開示。PR を提出する際は、LLM が実質的に寄与した部分、および自分で書いていない、または完全には理解していない部分を申告してください。

## 謝辞

- 名前（nanochat）は、私の以前のプロジェクト [nanoGPT](https://github.com/karpathy/nanoGPT) に由来します。nanoGPT は事前学習のみをカバーしていました。
- nanochat は [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) にも触発されています。これは nanoGPT リポジトリを明確な指標とリーダーボードでゲーム化したもので、その多くのアイデアと事前学習の実装の一部を借用しています。
- fineweb と smoltalk を提供してくれた [HuggingFace](https://huggingface.co/) に感謝します。
- このプロジェクトの開発に使用した計算リソースを提供してくれた [Lambda](https://lambda.ai/service/gpu-cloud) に感謝します。
- チーフ LLM ウィスパラー 🧙‍♂️ の Alec Radford に、助言/指導をいただいたことに感謝します。
- nanochat の issue、プルリクエスト、ディスカッションの管理を手伝ってくれたリポジトリ czar の Sofie [@svlandeg](https://github.com/svlandeg) に感謝します。

## 引用

研究で nanochat が役立った場合は、以下のように簡単に引用してください:

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## ライセンス

MIT
