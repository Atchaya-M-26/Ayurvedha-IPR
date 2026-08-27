from pathlib import Path
from typing import Literal
import json
import csv
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .retrieval import search_chunks


ROOT = Path(__file__).resolve().parent.parent
LEGAL_REGISTRY = ROOT / "data" / "legal_documents.json"
PATHWAY_MAP = ROOT / "data" / "ipr_pathway_map.csv"
LEGAL_RULES = ROOT / "data" / "legal_rules.json"

app = FastAPI(title="IP-SAKTI Sahayak API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AssessmentRequest(BaseModel):
    product_name: str = Field(min_length=1)
    intended_use: str = Field(min_length=1)
    ingredients: str = Field(min_length=1)
    classical_source: Literal["yes", "no", "unknown"]
    new_formulation: Literal["yes", "no", "unknown"]
    product_form: str = Field(min_length=1)
    biological_resource: Literal["yes", "no", "unknown"]
    associated_tk: Literal["yes", "no", "unknown"]
    jurisdiction: Literal["india", "international"]
    ipr_type: Literal["patent", "trademark", "design", "gi"]
    technical_innovation: Literal["yes", "no", "unknown"] = "unknown"
    publicly_disclosed: Literal["yes", "no", "unknown"] = "unknown"
    trademark_distinctive: Literal["yes", "no", "unknown"] = "unknown"
    visual_design_new: Literal["yes", "no", "unknown"] = "unknown"
    geographical_link: Literal["yes", "no", "unknown"] = "unknown"
    applicant_indian: Literal["yes", "no", "unknown"] = "unknown"
    abs_permission: Literal["yes", "no", "unknown"] = "unknown"
    language: str = "en"


def supported_languages() -> list[dict]:
    try:
        return json.loads((ROOT / "data" / "languages.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return [{"code": "en", "name": "English"}]


INDIC_LANGUAGE_CODES = {
    "hi": "hin_Deva",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "bn": "ben_Beng",
}
_INDIC_TRANSLATOR = None


def translate_with_indictrans2(text: str, target_language: str) -> dict:
    """Translate English explanatory text with IndicTrans2 when locally configured.

    The imports and model load are intentionally lazy. The legal assessment remains
    available in English when the optional ML dependencies/model are not installed.
    """
    if target_language == "en":
        return {"status": "not_required", "text": text, "provider": "none"}
    target_code = INDIC_LANGUAGE_CODES.get(target_language)
    if not target_code:
        return {"status": "unsupported", "text": text, "provider": "indictrans2"}

    global _INDIC_TRANSLATOR
    try:
        if _INDIC_TRANSLATOR is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            from IndicTransToolkit import IndicProcessor

            model_name = os.getenv("INDICTRANS2_MODEL", "ai4bharat/indictrans2-en-indic-1B")
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
            processor = IndicProcessor(inference=True)
            _INDIC_TRANSLATOR = (tokenizer, model, processor)

        tokenizer, model, processor = _INDIC_TRANSLATOR
        batch = processor.preprocess_batch([text], src_lang="eng_Latn", tgt_lang=target_code)
        inputs = tokenizer(batch, truncation=True, padding="longest", return_tensors="pt")
        generated = model.generate(
            **inputs,
            num_beams=5,
            num_return_sequences=1,
            max_length=256,
        )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        translated = processor.postprocess_batch(decoded, lang=target_code)[0]
        return {"status": "translated", "text": translated, "provider": "indictrans2"}
    except ImportError:
        return {
            "status": "not_configured",
            "text": text,
            "provider": "indictrans2",
            "message": "Install IndicTrans2 dependencies to enable local translation.",
        }
    except Exception as exc:
        return {
            "status": "error",
            "text": text,
            "provider": "indictrans2",
            "message": f"IndicTrans2 translation was unavailable: {exc.__class__.__name__}.",
        }

def classify_product(item: AssessmentRequest) -> tuple[str, str]:
    use = item.intended_use.lower()
    if any(word in use for word in ("food", "beverage", "nutrition", "eat", "drink")):
        return "ayurveda_aahar", "The stated intended use is food, beverage, or nutrition related."
    if any(word in use for word in ("skin", "hair", "beauty", "cosmetic", "topical")):
        return "cosmetic", "The stated intended use is cosmetic or topical."
    if item.classical_source == "yes" and item.new_formulation == "no":
        return "classical_medicine", "The product is reported as based on an existing classical source."
    if item.new_formulation == "yes":
        return "proprietary_new_formulation", "The product is reported as newly developed or non-classical."
    if any(word in item.ingredients.lower() for word in ("extract", "isolated", "standardized phytochemical")):
        return "phytopharmaceutical_candidate", "The ingredient description suggests a plant extract or phytochemical route."
    return "requires_expert_classification", "The available answers do not establish a reliable category."


def check(status: str, reason: str, source: str = "Dataset pending") -> dict:
    return {"status": status, "reason": reason, "source": source}


def pathway_sources(category: str, ipr_type: str) -> tuple[list[str], list[dict]]:
    """Resolve applicable legal source IDs from the editable CSV pathway map."""
    try:
        with PATHWAY_MAP.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except FileNotFoundError:
        rows = []
    matching = [row for row in rows if row["product_category"] == category and row["ipr_type"] == ipr_type]
    if not matching:
        matching = [row for row in rows if row["ipr_type"] == ipr_type]
    ids = []
    for row in matching:
        ids.extend(item for item in row["source_ids"].split(";") if item)
    try:
        registered = json.loads(LEGAL_REGISTRY.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        registered = []
    sources = [source for source in registered if source.get("document_id") in set(ids)]
    return list(dict.fromkeys(ids)), sources


def evaluate_rules(item: AssessmentRequest) -> list[dict]:
    try:
        rules = json.loads(LEGAL_RULES.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        rules = []
    evaluated = []
    for rule in rules:
        if rule["ipr_type"] not in {"any", item.ipr_type}:
            continue
        trigger = rule["trigger"]
        active = trigger == "always" or (trigger == "associated_tk_yes" and item.associated_tk == "yes") or (trigger == "biological_resource_yes" and item.biological_resource == "yes")
        if active:
            status = rule["status"]
            reason = rule["reason"]
            if rule["rule_id"] == "PAT-NOVELTY-01":
                if item.technical_innovation == "yes" and item.publicly_disclosed == "no":
                    status, reason = "preliminarily_supported", "The answers indicate a technical innovation that has not been publicly disclosed; formal prior-art searching is still required."
                elif item.technical_innovation == "no" or item.publicly_disclosed == "yes":
                    status, reason = "attention", "The information provided does not indicate a new technical innovation, and the product is stated to have been publicly disclosed. These factors may create patentability concerns; a formal prior-art and patentability assessment is required."
            elif rule["rule_id"] == "PAT-TK-EXCLUSION-01":
                if item.associated_tk == "yes":
                    status, reason = "attention", "The formulation uses ingredients associated with traditional knowledge. Check relevant traditional-knowledge sources and determine whether the claimed formulation or use is already known before assessing patentability."
            elif rule["rule_id"] == "ABS-REVIEW-01":
                if item.abs_permission == "yes":
                    status, reason = "needs_review", "Biological resources are indicated and the user reports that ABS permission or compliance has been addressed. Verify whether the applicable biodiversity and ABS requirements are triggered and whether the reported step is sufficient."
                elif item.abs_permission in {"no", "unknown"}:
                    status, reason = "needs_review", "Biological resources are indicated. Determine whether applicable biodiversity or ABS requirements are triggered based on the resource, source, use, applicant or entity, and applicable Indian law."
            elif rule["rule_id"] == "TM-DISTINCTIVENESS-01":
                if item.trademark_distinctive == "yes":
                    status, reason = "preliminarily_supported", "The proposed mark is reported as distinctive; a conflict search is still required."
                elif item.trademark_distinctive == "no":
                    status, reason = "attention", "The proposed mark is reported as non-distinctive and may face refusal."
            elif rule["rule_id"] == "DES-VISUAL-01":
                if item.visual_design_new == "yes" and item.publicly_disclosed == "no":
                    status, reason = "preliminarily_supported", "The design is reported as new and not publicly disclosed; formal examination is still required."
                elif item.visual_design_new == "no" or item.publicly_disclosed == "yes":
                    status, reason = "attention", "The answers indicate that the design may not be new or may have been publicly disclosed."
            elif rule["rule_id"] == "GI-ORIGIN-01":
                if item.geographical_link == "yes":
                    status, reason = "preliminarily_supported", "A geographical link is reported; evidence from the producer group and region is still required."
                elif item.geographical_link == "no":
                    status, reason = "attention", "No qualifying geographical link is reported, which may prevent GI protection."
            evaluated.append({
                "rule_id": rule["rule_id"],
                "name": rule["name"],
                "status": status,
                "reason": reason,
                "source_ids": rule["source_ids"],
                "provisions": rule.get("provisions", []),
            })
    return evaluated


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": app.version}


@app.get("/api/languages")
def languages() -> dict:
    return {"languages": supported_languages()}


@app.get("/api/legal-sources")
def legal_sources() -> dict:
    """Return the registered legal sources available to the future RAG pipeline."""
    try:
        sources = json.loads(LEGAL_REGISTRY.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        sources = []
    return {"count": len(sources), "sources": sources}


@app.get("/api/legal-search")
def legal_search(q: str, limit: int = 5) -> dict:
    """Search indexed local legal text and return citation-ready chunks."""
    limit = max(1, min(limit, 20))
    results = search_chunks(q, limit)
    return {"query": q, "count": len(results), "results": results}


@app.post("/api/assess")
def assess(item: AssessmentRequest) -> dict:
    category, category_reason = classify_product(item)
    source_ids, applicable_sources = pathway_sources(category, item.ipr_type)
    rule_results = evaluate_rules(item)
    retrieval_query = " ".join([
        item.ipr_type,
        item.jurisdiction,
        category,
        item.intended_use,
        item.ingredients,
        "traditional knowledge" if item.associated_tk == "yes" else "",
        "access benefit sharing" if item.biological_resource == "yes" else "",
    ])
    retrieved_sources = search_chunks(retrieval_query, limit=5)
    confidence = "high" if all(rule["status"] == "preliminarily_supported" for rule in rule_results) and rule_results else ("medium" if category != "requires_expert_classification" else "low")
    summary = {"preliminarily_supported": 0, "attention": 0, "action_required": 0, "needs_review": 0}
    for rule in rule_results:
        summary[rule["status"]] = summary.get(rule["status"], 0) + 1
    language = item.language if item.language in {language["code"] for language in supported_languages()} else "en"
    translation = translate_with_indictrans2(
        f"{category_reason} Recommendation: Consult an IP facilitator before filing or making commercial or regulatory decisions.",
        language,
    )
    return {
        "product": item.product_name,
        "jurisdiction": item.jurisdiction,
        "language": language,
        "ipr_type": item.ipr_type,
        "classification": {"category": category, "reason": category_reason},
        "applicable_sources": applicable_sources,
        "source_ids": source_ids,
        "rule_results": rule_results,
        "checks": [],
        "summary": summary,
        "confidence": confidence,
        "recommendation": "Consult an IP facilitator before filing or making commercial/regulatory decisions.",
        "translation": translation,
        "retrieval": {
            "status": "ready" if retrieved_sources else "pending",
            "query": retrieval_query,
            "message": "Matching local legal passages are shown below." if retrieved_sources else "Official legal documents have not yet been indexed. This MVP provides structured preliminary routing only.",
            "sources": retrieved_sources,
        },
    }


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
