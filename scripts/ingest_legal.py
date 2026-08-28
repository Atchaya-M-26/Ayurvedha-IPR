"""Create a page-aware JSONL legal index from files in data/legal/."""

import hashlib
import html
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "data" / "legal"
OUTPUT = ROOT / "data" / "legal_chunks.jsonl"
REGISTRY = ROOT / "data" / "legal_documents.json"
INTERNATIONAL_REGISTRY = ROOT / "data" / "international_legal_documents.json"


def chunks(text: str, size: int = 1400, overlap: int = 180):
    clean = re.sub(r"\s+", " ", text).strip()
    start = 0
    while start < len(clean):
        end = min(start + size, len(clean))
        yield clean[start:end]
        if end == len(clean):
            break
        start = end - overlap


def extract_file(path: Path):
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        for page_number, page in enumerate(reader.pages, start=1):
            yield page_number, page.extract_text() or ""
    elif path.suffix.lower() in {".txt", ".md", ".html", ".htm"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix.lower() in {".html", ".htm"}:
            text = re.sub(r"<script\b[^>]*>.*?</script>", " ", text, flags=re.IGNORECASE | re.DOTALL)
            text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.IGNORECASE | re.DOTALL)
            text = re.sub(r"<[^>]+>", " ", text)
            text = html.unescape(text)
        yield None, text


def source_metadata(path: Path) -> dict:
    document_id = path.stem
    registry = []
    for registry_path in (REGISTRY, INTERNATIONAL_REGISTRY):
        try:
            registry.extend(json.loads(registry_path.read_text(encoding="utf-8")))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    match = next((item for item in registry if item.get("document_id") == document_id), {})
    return {
        "source_url": match.get("source_url", ""),
        "document_id": match.get("document_id", document_id),
        "last_verified_date": match.get("last_verified_date", ""),
        "jurisdiction": match.get("jurisdiction", "india"),
    }


def main():
    records = []
    for path in sorted(SOURCE_DIR.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        # Prefer a downloaded statute/rules PDF over the portal page that only
        # repeats navigation and download links for the same document.
        if path.suffix.lower() in {".html", ".htm"} and path.with_suffix(".pdf").exists():
            continue
        metadata = source_metadata(path)
        for page_number, text in extract_file(path):
            for chunk_number, chunk_text in enumerate(chunks(text)):
                digest = hashlib.sha1(f"{path}:{page_number}:{chunk_number}".encode()).hexdigest()[:16]
                records.append({
                    "chunk_id": digest,
                    "file_name": path.name,
                    "page_number": page_number,
                    "chunk_number": chunk_number,
                    "text": chunk_text,
                    **metadata,
                })
    OUTPUT.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records), encoding="utf-8")
    print(f"Indexed {len(records)} chunks from {SOURCE_DIR}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
