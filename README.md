# IP-SAKTI Sahayak

An India-focused MVP for preliminary Ayurveda product classification and IP pathway guidance.

## Current scope

- Product questionnaire
- Rule-based product classification
- IPR pathway suggestions for Patent, Trademark, Design, and GI
- Explainable checks with status, reason, and confidence
- Placeholder legal retrieval response until official source documents are added

This is preliminary decision support, not legal advice or a substitute for an IP professional.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000 in a browser.

## Add legal datasets later

Place official PDFs or text extracts in `data/legal/` and record metadata in `data/legal_documents.json`. The CSV files `legal_sources.csv`, `ipr_pathway_map.csv`, and `tkdl_public_information.csv` contain the first structured seed data. The API endpoint `/api/legal-sources` exposes the registry. The next implementation step will add document ingestion, chunking, embeddings, vector search, and citation-grounded retrieval.

## Index local legal documents

Copy approved PDFs or text extracts into `data/legal/`, then run:

```powershell
python scripts/ingest_legal.py
```

The page-aware index is written to `data/legal_chunks.jsonl`. Search it through `/api/legal-search?q=patentability` or use it as the source layer for the later embedding/vector-search implementation.

Each assessment now automatically searches the local index and includes matching page-aware passages in `retrieval.sources`.

Applicable legal sources are resolved from `data/ipr_pathway_map.csv`, so pathway mappings can be updated without changing backend code.

Explainable checks are configured in `data/legal_rules.json` and returned as product-specific `rule_results` in every assessment. The questionnaire evidence changes each rule status; unknown evidence remains `needs_review`.

## Multilingual output

The form includes Indian-language output selection. The default translation adapter is IndicTrans2, using the local `ai4bharat/indictrans2-en-indic-1B` model for Hindi, Tamil, Telugu, and Bengali. The adapter is lazy and falls back to English until its optional dependencies and model are installed.

Install the optional translation packages in the same environment as the API:

```powershell
pip install torch transformers sentencepiece IndicTransToolkit
```

The first translated request downloads the model from Hugging Face. You can select another compatible model with `INDICTRANS2_MODEL`. Legal citations, provisions, and source text remain authoritative and are not machine-translated; only explanatory text is translated.
