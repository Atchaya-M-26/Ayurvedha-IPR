"""Create a page-aware JSONL legal index from files in data/legal/."""

import hashlib
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "data" / "legal"
OUTPUT = ROOT / "data" / "legal_chunks.jsonl"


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
        yield None, path.read_text(encoding="utf-8", errors="ignore")


def main():
    records = []
    for path in sorted(SOURCE_DIR.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        for page_number, text in extract_file(path):
            for chunk_number, chunk_text in enumerate(chunks(text)):
                digest = hashlib.sha1(f"{path}:{page_number}:{chunk_number}".encode()).hexdigest()[:16]
                records.append({
                    "chunk_id": digest,
                    "file_name": path.name,
                    "page_number": page_number,
                    "chunk_number": chunk_number,
                    "text": chunk_text,
                    "source_url": "",
                    "document_id": "",
                    "last_verified_date": "",
                })
    OUTPUT.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records), encoding="utf-8")
    print(f"Indexed {len(records)} chunks from {SOURCE_DIR}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()

