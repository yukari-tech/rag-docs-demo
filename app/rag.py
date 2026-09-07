"""
RAGの検索(retrieval)部分を担当するモジュール。

data/articles/*.md を読み込んで埋め込みベクトル化し、メモリ上に保持したうえで、
質問に近い記事をコサイン類似度で検索する。
"""

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
ARTICLES_DIR = BASE_DIR / "data" / "articles"

EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

_model: SentenceTransformer | None = None
_titles: list[str] = []
_bodies: list[str] = []
_embeddings: np.ndarray | None = None


def _parse_article(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8").strip()
    lines = text.splitlines()
    if lines and lines[0].startswith("#"):
        title = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
    else:
        title = path.stem
        body = text
    return title, body


def _ensure_loaded() -> None:
    """初回アクセス時にのみ、記事の読み込みと埋め込み計算を行う。"""
    global _model, _titles, _bodies, _embeddings
    if _embeddings is not None:
        return

    paths = sorted(ARTICLES_DIR.glob("*.md"))
    if not paths:
        raise RuntimeError(f"記事が見つかりません: {ARTICLES_DIR}")

    for path in paths:
        title, body = _parse_article(path)
        _titles.append(title)
        _bodies.append(body)

    _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    # タイトル+本文をまとめて埋め込むことで、タイトルの言い回しにも検索がヒットしやすくする
    corpus = [f"{t}\n{b}" for t, b in zip(_titles, _bodies)]
    _embeddings = _model.encode(corpus, normalize_embeddings=True)


def search(query: str, top_k: int = 3) -> list[dict]:
    """質問に近い記事を、コサイン類似度が高い順に top_k 件返す。"""
    _ensure_loaded()
    assert _model is not None and _embeddings is not None

    query_vec = _model.encode([query], normalize_embeddings=True)[0]
    scores = _embeddings @ query_vec  # 正規化済みベクトル同士の内積 = コサイン類似度

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for i in top_indices:
        body = _bodies[i]
        snippet = body if len(body) <= 120 else body[:120] + "…"
        results.append(
            {
                "title": _titles[i],
                "body": body,
                "snippet": snippet,
                "score": float(scores[i]),
            }
        )
    return results
