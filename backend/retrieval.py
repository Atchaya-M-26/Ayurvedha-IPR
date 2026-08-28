import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = ROOT / "data" / "legal_chunks.jsonl"


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]{3,}", text.lower())}


def load_chunks() -> list[dict]:
    if not INDEX_PATH.exists():
        return []
    chunks = []
    for line in INDEX_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            chunks.append(json.loads(line))
    return chunks


def search_chunks(query: str, limit: int = 5, jurisdiction: str | None = None) -> list[dict]:
    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    results = []
    for chunk in load_chunks():
        if jurisdiction and chunk.get("jurisdiction", "india") != jurisdiction:
            continue
        text_tokens = _tokens(chunk.get("text", ""))
        overlap = query_tokens & text_tokens
        if overlap:
            score = len(overlap) / max(len(query_tokens), 1)
            result = dict(chunk)
            result["score"] = round(score, 3)
            results.append(result)
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:limit]
