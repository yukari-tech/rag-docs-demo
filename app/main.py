"""
RAG式 ヘルプセンターQ&A デモ
==============================
社内のヘルプセンター記事(data/articles/*.md)をベクトル検索で絞り込み、
関連する記事だけをもとにClaudeが回答するデモアプリです。

FAQボット版(faq-bot-demo)との違い:
    記事数が多くFAQのように全文をそのままプロンプトに詰め込みにくい場合を想定し、
    質問に関連する記事を埋め込みベクトルの類似度検索で数件だけ抜き出してから
    Claudeに渡す、RAG(Retrieval-Augmented Generation)構成にしています。

起動方法:
    uv run uvicorn app.main:app --reload

環境変数:
    ANTHROPIC_API_KEY - Anthropic の APIキー (.env に設定してください)
"""

import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app import rag
from app.schemas import AskRequest, AskResponse, SourceChunk

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"

MODEL_NAME = "claude-sonnet-5"
TOP_K = 3

app = FastAPI(title="RAG式 ヘルプセンターQ&A デモ")


def build_system_prompt(chunks: list[dict]) -> str:
    context = "\n\n".join(f"--- 記事: {c['title']} ---\n{c['body']}" for c in chunks)
    return (
        "あなたはあるオンラインショップのカスタマーサポート担当です。\n"
        "以下は、お客様の質問に関連しそうなヘルプセンター記事を検索で抜き出したものです。\n"
        "この記事に書かれている内容だけを根拠にして、日本語で簡潔に回答してください。\n"
        "記事に書かれていない内容を聞かれた場合は、憶測で答えずに"
        "「恐れ入りますが、その内容につきましてはサポート窓口までお問い合わせください」"
        "と案内してください。\n\n"
        f"{context}\n"
        "--- 記事ここまで ---"
    )


@app.get("/")
def index():
    return FileResponse(STATIC_INDEX)


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question は必須です")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail=(
                "ANTHROPIC_API_KEY が設定されていません。"
                ".env ファイルに設定してください(.env.example を参照)。"
            ),
        )

    chunks = rag.search(question, top_k=TOP_K)
    system_prompt = build_system_prompt(chunks)

    client = Anthropic(api_key=api_key)
    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=500,
        system=system_prompt,
        messages=[{"role": "user", "content": question}],
    )

    answer_text = "".join(block.text for block in message.content if block.type == "text")

    return AskResponse(
        answer=answer_text,
        sources=[
            SourceChunk(title=c["title"], snippet=c["snippet"], score=round(c["score"], 3))
            for c in chunks
        ],
    )
