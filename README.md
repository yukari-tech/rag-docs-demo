# RAG式 ヘルプセンターQ&A デモ

ベクトル検索(RAG: Retrieval-Augmented Generation)を使って、ヘルプセンター記事に基づいた問い合わせ自動応答を行うデモアプリです。
[faq-bot-demo](https://github.com/yukari-tech/faq-bot-demo)(FAQを丸ごとプロンプトに詰め込む方式)の発展版として作成しました。

## できること

- `data/articles/` に用意した14本のヘルプセンター記事を、埋め込みベクトルに変換してメモリ上に保持します
- お客様の質問が来ると、まず質問文に近い記事をベクトル検索(コサイン類似度)で数件だけ絞り込みます
- 絞り込んだ記事の内容だけを根拠にして、Claudeが日本語で回答します
- 回答の下に、実際に参照した記事タイトルと類似度スコアを表示し、「なぜその回答になったか」を確認できます
- 記事に載っていない質問には、憶測で答えずに「サポート窓口へ」と案内します(ハルシネーション対策)

## FAQボット版との違い

FAQボット版(`faq-bot-demo`)は、FAQ件数が少ないためすべてをそのままシステムプロンプトに詰め込んでいました。
このデモは、記事数が増えて全文を詰め込みにくくなった場合を想定し、質問に関連する記事だけを検索して渡す構成にしています。
実際の案件で「マニュアルが何十ページもある」「ナレッジベースの記事数が多い」場合は、この構成が土台になります。

## セットアップ

```bash
git clone <このリポジトリのURL>
cd rag-docs-demo
uv sync

cp .env.example .env
# .env を開いて ANTHROPIC_API_KEY に自分のAPIキーを設定してください

uv run uvicorn app.main:app --reload
```

依存関係の管理には [uv](https://docs.astral.sh/uv/) を使用しています。`uv sync` で `pyproject.toml` に基づいた仮想環境が自動的に作成されます。

初回起動時、埋め込みモデル(`paraphrase-multilingual-MiniLM-L12-v2`)のダウンロードが走るため、少し時間がかかります(数百MB程度)。2回目以降はキャッシュされるため高速になります。

起動後、ブラウザで http://localhost:8000 を開くとチャットUIが表示されます。

## APIとして直接呼び出す場合

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "返品できますか？"}'
```

## 技術構成

- Python / FastAPI(パッケージ管理: uv)
- 埋め込みモデル: `sentence-transformers`(`paraphrase-multilingual-MiniLM-L12-v2`、ローカルで動作・追加APIキー不要)
- 検索: numpyによるコサイン類似度計算(軽量なインメモリ実装)
- 生成: Anthropic Claude API (`claude-sonnet-5`)
- フロントエンドはReact(CDN読み込み、ビルド不要)

## 補足

これはポートフォリオ・提案用のデモです。実際の案件では、記事数がさらに増える場合はChromaDBやPineconeなどの専用ベクトルDB導入、検索精度を上げたい場合はハイブリッド検索(キーワード検索との併用)や、より高性能な埋め込みモデル・再ランキングの導入もご提案可能です。
