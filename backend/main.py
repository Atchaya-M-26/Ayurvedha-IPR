from pathlib import Path
from typing import Literal
import json
import csv
import os
import re

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .retrieval import load_chunks, search_chunks


ROOT = Path(__file__).resolve().parent.parent
LEGAL_REGISTRY = ROOT / "data" / "legal_documents.json"
INTERNATIONAL_REGISTRY = ROOT / "data" / "international_legal_documents.json"
PATHWAY_MAP = ROOT / "data" / "ipr_pathway_map.csv"
INTERNATIONAL_PATHWAY_MAP = ROOT / "data" / "international_ipr_pathway_map.csv"
LEGAL_RULES = ROOT / "data" / "legal_rules.json"
INTERNATIONAL_RULES = ROOT / "data" / "international_legal_rules.json"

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


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    state: dict = Field(default_factory=dict)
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
        return "herbal_medicinal_product_candidate", "The product is described as an Ayurvedic/herbal product containing plant-derived ingredients. Its exact regulatory classification depends on formulation, claims, intended use, and applicable AYUSH/drug regulations."
    return "requires_expert_classification", "The available answers do not establish a reliable category."


def check(status: str, reason: str, source: str = "Dataset pending") -> dict:
    return {"status": status, "reason": reason, "source": source}


def load_registry(jurisdiction: str = "india") -> list[dict]:
    registry_path = INTERNATIONAL_REGISTRY if jurisdiction == "international" else LEGAL_REGISTRY
    try:
        return json.loads(registry_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def pathway_sources(category: str, ipr_type: str, jurisdiction: str = "india") -> tuple[list[str], list[dict]]:
    """Resolve applicable legal source IDs from the editable CSV pathway map."""
    pathway_map = INTERNATIONAL_PATHWAY_MAP if jurisdiction == "international" else PATHWAY_MAP
    try:
        with pathway_map.open(encoding="utf-8", newline="") as stream:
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
        registered = load_registry(jurisdiction)
    except (FileNotFoundError, json.JSONDecodeError):
        registered = []
    # A registry entry alone is not evidence that its text is available to RAG.
    # Only expose sources whose document has at least one indexed chunk.
    indexed_ids = {chunk.get("document_id") for chunk in load_chunks()}
    indexed_ids.discard(None)
    available_ids = [source_id for source_id in dict.fromkeys(ids) if source_id in indexed_ids]
    sources = [source for source in registered if source.get("document_id") in set(available_ids)]
    return available_ids, sources


def india_route_check(item: AssessmentRequest, category: str) -> dict:
    """Explain the India regulatory route without treating classification as legal advice."""
    if category == "classical_medicine":
        return check(
            "needs_review",
            "The answers suggest a classical formulation. Confirm the exact First-Schedule source, ingredients, dosage form, manufacturing licence route, and claims before relying on this classification.",
            "DRUGS-COSMETICS-RULES-1945; CDSCO-TRADITIONAL-DRUGS",
        ) | {
            "rule_id": "IND-REGULATORY-ROUTE-01",
            "name": "AYUSH/classical medicine route",
            "provisions": ["Drugs and Cosmetics Act, 1940", "Drugs and Cosmetics Rules, 1945"],
        }
    if category == "proprietary_new_formulation":
        return check(
            "needs_review",
            "The product is described as new or proprietary. Confirm whether it falls within the applicable AYUSH drug category and what evidence, licence, labelling, and claims controls apply before marketing.",
            "DRUGS-COSMETICS-RULES-1945; CDSCO-TRADITIONAL-DRUGS",
        ) | {
            "rule_id": "IND-REGULATORY-ROUTE-01",
            "name": "AYUSH/proprietary medicine route",
            "provisions": ["Drugs and Cosmetics Act, 1940", "Drugs and Cosmetics Rules, 1945"],
        } 
    if category == "herbal_medicinal_product_candidate":
        return check(
            "needs_review",
            "The product is described as an Ayurvedic/herbal medicinal product candidate containing plant-derived ingredients. Plant extracts do not automatically make a product a phytopharmaceutical. Verify the formulation, claims, intended use, dosage form, evidence, and applicable AYUSH/drug regulations.",
            "DRUGS-COSMETICS-RULES-1945; CDSCO-TRADITIONAL-DRUGS",
        ) | {
            "rule_id": "IND-REGULATORY-ROUTE-01",
            "name": "Ayurvedic/herbal medicinal product route",
            "provisions": ["Drugs and Cosmetics Act, 1940", "Drugs and Cosmetics Rules, 1945", "Applicable AYUSH requirements"],
        }
    if category == "ayurveda_aahar":
        return check(
            "needs_review",
            "The intended use suggests an Ayurveda-Aahara or food route. Confirm the exact FSSAI category, permitted ingredients, claims, labelling, and licensing requirements; this assistant does not determine compliance from ingredients alone.",
            "FSSAI-REGULATIONS",
        ) | {
            "rule_id": "IND-REGULATORY-ROUTE-01",
            "name": "Ayurveda-Aahara/food route",
            "provisions": ["Applicable FSSAI Ayurveda-Aahara regulations", "Food safety and labelling requirements"],
        }
    if category == "cosmetic":
        return check(
            "needs_review",
            "The intended use suggests a cosmetic route. Confirm the product claims, ingredients, manufacturing and labelling requirements under the applicable cosmetics framework; topical use alone is not a final legal classification.",
            "DRUGS-COSMETICS-ACT-1940; DRUGS-COSMETICS-RULES-1945",
        ) | {
            "rule_id": "IND-REGULATORY-ROUTE-01",
            "name": "Cosmetic route",
            "provisions": ["Drugs and Cosmetics Act, 1940", "Drugs and Cosmetics Rules, 1945"],
        }
    if category == "phytopharmaceutical_candidate":
        return check(
            "needs_review",
            "The ingredient description may indicate an extract or phytochemical route. Verify the regulatory definition, identity, source, quality data, safety/effectiveness evidence, and applicable licence before reaching a conclusion.",
            "DRUGS-COSMETICS-RULES-1945; CDSCO-TRADITIONAL-DRUGS",
        ) | {
            "rule_id": "IND-REGULATORY-ROUTE-01",
            "name": "Phytopharmaceutical candidate route",
            "provisions": ["Drugs and Cosmetics Act, 1940", "Drugs and Cosmetics Rules, 1945"],
        }
    return check(
        "needs_review",
        "The available product description is not sufficient to establish the Indian regulatory category. Confirm intended claims, composition, dosage/form, and source text with an AYUSH regulatory professional.",
        "CDSCO-TRADITIONAL-DRUGS; FSSAI-REGULATIONS",
    ) | {
        "rule_id": "IND-REGULATORY-ROUTE-01",
        "name": "Indian regulatory classification",
        "provisions": ["Drugs and Cosmetics Act, 1940", "Applicable AYUSH/FSSAI framework"],
    }


def india_evidence_check(item: AssessmentRequest) -> dict:
    missing = []
    if item.ipr_type == "patent":
        if item.technical_innovation == "unknown":
            missing.append("technical innovation")
        if item.publicly_disclosed == "unknown":
            missing.append("public disclosure history")
    if item.biological_resource == "yes":
        if item.applicant_indian == "unknown":
            missing.append("applicant/entity status")
        if item.abs_permission == "unknown":
            missing.append("ABS status")
    if item.associated_tk == "unknown":
        missing.append("traditional-knowledge connection")
    reason = (
        "Important India-specific facts are missing: " + ", ".join(missing) + ". The result is a triage assessment and must not be treated as a filing or compliance conclusion."
        if missing else
        "The main India-specific screening facts were provided, but formal searches, documentary verification, and professional review are still required."
    )
    return {
        "rule_id": "IND-EVIDENCE-COMPLETENESS-01",
        "name": "Evidence completeness",
        "status": "needs_review" if missing else "preliminarily_supported",
        "reason": reason,
        "source": "User-provided facts; formal verification required",
        "source_ids": [],
        "provisions": [],
    }


def build_pathway_summary(item: AssessmentRequest, category: str, rule_results: list[dict]) -> dict:
    """Create a plain-language product-to-legal pathway for the assessment view."""
    category_labels = {
        "classical_medicine": "Classical Ayurveda medicine",
        "proprietary_new_formulation": "Proprietary/new formulation",
        "phytopharmaceutical_candidate": "Ayurvedic/herbal medicinal product candidate",
        "herbal_medicinal_product_candidate": "Ayurvedic/herbal medicinal product candidate",
        "ayurveda_aahar": "Ayurveda-Aahara/food product",
        "cosmetic": "Cosmetic/topical product",
        "requires_expert_classification": "Unresolved Ayurveda product category",
    }
    ip_routes = {
        "patent": "Patent route: assess novelty, inventive step, industrial applicability, exclusions, TK overlap, and prior art.",
        "trademark": "Trademark route: assess distinctiveness, prohibited marks, and conflicting marks in the relevant class.",
        "design": "Design route: assess whether the visual appearance is new, original, and not previously disclosed.",
        "gi": "GI route: assess the qualifying geographical link, producer group, and evidence connecting the product to the region.",
    }
    missing = []
    if item.ipr_type == "patent":
        if item.technical_innovation == "unknown": missing.append("whether there is a technical innovation/inventive step")
        if item.publicly_disclosed == "unknown": missing.append("public disclosure or prior-publication history")
    if category == "classical_medicine":
        missing.append("exact First-Schedule classical text, formulation reference, dosage form, and claims")
    if item.biological_resource == "yes":
        if item.applicant_indian == "unknown": missing.append("applicant/entity status for biodiversity screening")
        if item.abs_permission == "unknown": missing.append("ABS permission, disclosure, or compliance status")
        missing.append("exact biological resource, place/source of access, and access date")
    if item.associated_tk == "unknown": missing.append("whether the formulation or claimed use is associated with documented traditional knowledge")
    if item.ipr_type == "trademark" and item.trademark_distinctive == "unknown": missing.append("distinctiveness and the proposed goods/services class")
    if item.ipr_type == "design" and item.visual_design_new == "unknown": missing.append("whether the visual design has been publicly disclosed")
    if item.ipr_type == "gi" and item.geographical_link == "unknown": missing.append("the product's qualifying geographical link and producer evidence")

    legal_issues = [rule["name"] for rule in rule_results if rule["rule_id"] != "PRODUCT-PROFILE-01"]
    next_steps = [
        "Confirm the missing facts and keep formulation, source, claims, and disclosure records.",
        f"Run the official {item.ipr_type} prior-art or registry search using the product name, ingredients, and relevant claims.",
        "Review the cited provisions and obtain an IP/AYUSH facilitator's opinion before filing, licensing, or marketing.",
    ]
    if item.biological_resource == "yes":
        next_steps.insert(1, "Verify the biodiversity/ABS position with the National Biodiversity Authority or the applicable State Biodiversity Board; do not assume permission is automatically required.")
    return {
        "category": category_labels.get(category, category.replace("_", " ")),
        "ip_route": ip_routes.get(item.ipr_type, "Confirm the relevant IP route."),
        "legal_issues": legal_issues,
        "missing_evidence": missing,
        "next_steps": next_steps,
    }


def product_profile_check(item: AssessmentRequest, category: str) -> dict:
    """Keep the explanation tied to the actual product facts, not only its IPR type."""
    ingredients = ", ".join(part.strip() for part in re.split(r"[,;\n]", item.ingredients) if part.strip())
    return {
        "rule_id": "PRODUCT-PROFILE-01",
        "name": "Product-specific profile",
        "status": "preliminarily_supported",
        "reason": f"This assessment is for '{item.product_name}', described as a {item.product_form} for {item.intended_use}. The listed ingredients/source are: {ingredients}.",
        "source_ids": [],
        "provisions": [],
    }


def chemical_safety_check(item: AssessmentRequest) -> dict | None:
    """Flag potentially hazardous chemical names without judging the finished formulation."""
    chemical_patterns = {
        "HCl / hydrochloric acid": r"(?<![a-z0-9])h\s*cl(?![a-z0-9])|\bhydrochloric\s+acid\b",
        "H2SO4 / sulfuric acid": r"(?<![a-z0-9])h\s*2\s*so\s*4(?![a-z0-9])|\b(?:sulfuric|sulphuric)\s+acid\b",
        "HNO3 / nitric acid": r"(?<![a-z0-9])h\s*no\s*3(?![a-z0-9])|\bnitric\s+acid\b",
        "NaOH / sodium hydroxide": r"(?<![a-z0-9])na\s*oh(?![a-z0-9])|\bsodium\s+hydroxide\b",
        "KOH / potassium hydroxide": r"(?<![a-z0-9])k\s*oh(?![a-z0-9])|\bpotassium\s+hydroxide\b",
        "hydrogen peroxide": r"\bhydrogen\s+peroxide\b|(?<![a-z0-9])h\s*2\s*o\s*2(?![a-z0-9])",
        "formaldehyde": r"\bformaldehyde\b|\bmethanal\b",
        "methanol": r"\bmethanol\b",
        "benzene": r"\bbenzene\b",
        "phenol": r"\bphenol\b",
    }
    ingredient_text = item.ingredients.lower()
    detected = [name for name, pattern in chemical_patterns.items() if re.search(pattern, ingredient_text)]
    if not detected:
        return None
    return {
        "rule_id": "CHEMICAL-SAFETY-01",
        "name": "Chemical safety caution",
        "status": "attention",
        "reason": (
            f"Potentially hazardous chemical name(s) detected in the ingredient text: {', '.join(detected)}. "
            "This is only a screening warning. A chemical may be safe or necessary in a finished product after "
            "controlled reaction, dilution, neutralisation, or removal, but the substance may cause harm when handled "
            "or used alone. Verify concentration, reaction by-products, final pH, residual levels, storage, PPE, SDS, "
            "manufacturing controls, and applicable product-safety rules before use or marketing. Do not mix chemicals "
            "based only on this assessment."
        ),
        "source_ids": [],
        "provisions": ["Safety Data Sheet (SDS) and concentration-specific safety review", "Applicable product, workplace, and labelling requirements"],
    }


def abs_product_review(item: AssessmentRequest) -> dict:
    """Explain ABS screening from the user's facts instead of making a blanket finding."""
    ingredients = ", ".join(part.strip() for part in re.split(r"[,;\n]", item.ingredients) if part.strip())
    missing = []
    if item.applicant_indian == "unknown":
        missing.append("applicant/entity status")
    if item.abs_permission == "unknown":
        missing.append("whether any ABS permission, disclosure, or compliance step has been addressed")

    if item.biological_resource == "yes":
        status = "needs_review"
        reason = (
            f"Product facts entered: '{item.product_name}' is described as a {item.product_form} "
            f"for {item.intended_use}. The listed biological-resource ingredients/sources are: {ingredients}. "
            "This indicates that biodiversity/ABS screening may be relevant, but it does not by itself prove "
            "that permission or benefit sharing is required. "
        )
        if missing:
            reason += "Missing for this screening: " + "; ".join(missing) + ". "
        else:
            reason += (
                f"Applicant/entity status is recorded as {item.applicant_indian}, and ABS status is recorded as "
                f"{item.abs_permission}. These answers still require documentary verification. "
            )
        reason += (
            "Next step: identify the exact biological resource and source, confirm the applicant/entity category, "
            "check whether the intended use and access date trigger the applicable Indian biodiversity/ABS rules, "
            "and verify any required filing, approval, disclosure, or benefit-sharing step with the NBA or an IP facilitator."
        )
    elif item.biological_resource == "no":
        status = "preliminarily_supported"
        reason = (
            f"The user reports that '{item.product_name}' does not involve a biological resource. "
            "No ABS issue is indicated from this answer, but verify the source of every listed ingredient "
            "before relying on this screening result."
        )
    else:
        status = "needs_review"
        reason = (
            f"The product '{item.product_name}' has not been confirmed as involving a biological resource. "
            f"The listed ingredients/sources are: {ingredients}. "
            "The resource status is missing, so an ABS conclusion cannot be formed. "
            "Next step: confirm whether any plant, animal, microorganism, genetic resource, or associated "
            "traditional knowledge was accessed and record its source before checking the applicable rules."
        )

    return {
        "rule_id": "ABS-REVIEW-01",
        "name": "Biological resource and ABS review",
        "status": status,
        "reason": reason,
        "source_ids": ["PATENTS-ACT-1970", "NBA-ABS"],
        "provisions": ["Patents Act, Section 10(4)(d)(ii)", "Biological Diversity Act, Section 6", "Biological Diversity Act, Section 21"],
    }


def official_search_targets(item: AssessmentRequest, category: str) -> dict:
    """Return official search portals and reproducible terms; never claim a clearance search was run."""
    terms = list(dict.fromkeys([
        item.product_name.strip(),
        item.product_form.strip(),
        category.replace("_", " "),
        *[part.strip() for part in re.split(r"[,;\n]", item.ingredients) if part.strip()],
    ]))
    india = [
        {"name": "IP India public search", "url": "https://ipindia.gov.in/patents-before-you-apply-public-search", "purpose": "Patent, trademark, and design registry entry points"},
        {"name": "IP India e-gateways", "url": "https://ipindia.gov.in/resource-links/e-gateways-resources", "purpose": "Official IP search and e-register links"},
    ]
    international = [
        {"name": "WIPO PATENTSCOPE", "url": "https://patentscope.wipo.int/search/en/search.jsf", "purpose": "International and participating national patent collections"},
        {"name": "WIPO Global Brand Database", "url": "https://branddb.wipo.int/en/", "purpose": "International marks and participating trademark/GI collections"},
        {"name": "WIPO Global Design Database", "url": "https://designdb.wipo.int/designdb/en/", "purpose": "Hague and participating design collections"},
    ]
    targets = india if item.jurisdiction == "india" else international
    return {
        "status": "external_search_required",
        "searched": False,
        "query_terms": terms,
        "targets": targets,
        "message": "Open the official portal and run the suggested searches. This application does not claim a clearance or prior-art result from a link alone.",
        "limitations": "Portal coverage, CAPTCHA/login, national collections, similarity, legal status, and search syntax vary. Review the complete records and consult an IP professional before filing.",
    }


def evaluate_rules(item: AssessmentRequest, jurisdiction: str = "india") -> list[dict]:
    try:
        rules_path = INTERNATIONAL_RULES if jurisdiction == "international" else LEGAL_RULES
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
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
            if jurisdiction == "india" and rule["rule_id"] == "PAT-NOVELTY-01":
                if item.technical_innovation == "yes" and item.publicly_disclosed == "no":
                    status, reason = "preliminarily_supported", "The answers indicate a technical innovation that has not been publicly disclosed; formal prior-art searching is still required."
                elif item.technical_innovation == "no" or item.publicly_disclosed == "yes":
                    status, reason = "attention", "The information provided does not indicate a new technical innovation, and the product is stated to have been publicly disclosed. These factors may create patentability concerns; a formal prior-art and patentability assessment is required."
            elif jurisdiction == "india" and rule["rule_id"] == "PAT-TK-EXCLUSION-01":
                if item.associated_tk == "yes":
                    status, reason = "attention", "The formulation uses ingredients associated with traditional knowledge. Check relevant traditional-knowledge sources and determine whether the claimed formulation or use is already known before assessing patentability."
            elif jurisdiction == "india" and rule["rule_id"] == "ABS-REVIEW-01":
                abs_review = abs_product_review(item)
                status, reason = abs_review["status"], abs_review["reason"]
            elif jurisdiction == "india" and rule["rule_id"] == "TM-DISTINCTIVENESS-01":
                if item.trademark_distinctive == "yes":
                    status, reason = "preliminarily_supported", "The proposed mark is reported as distinctive; a conflict search is still required."
                elif item.trademark_distinctive == "no":
                    status, reason = "attention", "The proposed mark is reported as non-distinctive and may face refusal."
            elif jurisdiction == "india" and rule["rule_id"] == "DES-VISUAL-01":
                if item.visual_design_new == "yes" and item.publicly_disclosed == "no":
                    status, reason = "preliminarily_supported", "The design is reported as new and not publicly disclosed; formal examination is still required."
                elif item.visual_design_new == "no" or item.publicly_disclosed == "yes":
                    status, reason = "attention", "The answers indicate that the design may not be new or may have been publicly disclosed."
            elif jurisdiction == "india" and rule["rule_id"] == "GI-ORIGIN-01":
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


CHAT_FIELDS = [
    ("product_name", "What is the name of your Ayurveda product?"),
    ("product_form", "What is its form—for example tablet, cream, powder or beverage?"),
    ("intended_use", "What is the intended use of the product?"),
    ("ingredients", "Please list the main ingredients and their source."),
    ("classical_source", "Is it based on an existing classical formulation? (Yes / No / Not sure)"),
    ("new_formulation", "Is this a new or proprietary formulation? (Yes / No / Not sure)"),
    ("biological_resource", "Does it involve a biological resource such as a plant, animal or microorganism? (Yes / No / Not sure)"),
    ("associated_tk", "Is it associated with traditional knowledge? (Yes / No / Not sure)"),
    ("jurisdiction", "Which jurisdiction do you need—India or International?"),
    ("ipr_type", "Which IPR type do you need—Patent, Trademark, Design or GI?"),
]


def chat_value(field: str, message: str) -> str:
    text = message.strip()
    lower = text.lower()
    if field in {"classical_source", "new_formulation", "biological_resource", "associated_tk"}:
        if lower in {"not sure", "not_sure", "unsure", "unknown", "maybe", "i don't know", "dont know", "i am not sure", "im not sure"} or "not sure" in lower or "unsure" in lower:
            return "unknown"
        if field == "new_formulation" and any(term in lower for term in ("new mixture", "special mixture", "new formulation", "planning to add", "planing to add", "i plan to")):
            return "yes"
        if field == "classical_source" and any(term in lower for term in ("not based", "not classical", "new mixture", "special mixture")):
            return "no"
        if lower in {"yes", "y", "ஆம்", "हां", "हाँ"} or lower.startswith("yes"):
            return "yes"
        if lower in {"no", "n", "இல்லை", "नहीं"} or lower.startswith("no"):
            return "no"
        return "unknown"
    if field == "jurisdiction":
        return "international" if "international" in lower or "global" in lower or "foreign" in lower else "india"
    if field == "ipr_type":
        if "trademark" in lower or "trade mark" in lower or "brand" in lower:
            return "trademark"
        if "design" in lower:
            return "design"
        if lower == "gi" or "geographical" in lower:
            return "gi"
        return "patent"
    return text


def valid_chat_answer(field: str, message: str) -> bool:
    """Reject empty, random-key, and unrecognized guided-chat answers."""
    text = message.strip()
    lower = text.lower()
    if len(text) < 2:
        return False
    if field in {"classical_source", "new_formulation", "biological_resource", "associated_tk"}:
        if lower in {"not sure", "not_sure", "unsure", "unknown", "maybe", "i don't know", "dont know", "i am not sure", "im not sure"} or "not sure" in lower or "unsure" in lower:
            return True
        return chat_value(field, text) != "unknown"
    if field == "jurisdiction":
        return any(term in lower for term in ("india", "indian", "international", "global", "foreign"))
    if field == "ipr_type":
        return any(term in lower for term in ("patent", "trademark", "trade mark", "brand", "design", "gi", "geographical"))
    letters = re.findall(r"[^\W\d_]", text, flags=re.UNICODE)
    if len(letters) < 2:
        return False
    # Keyboard noise such as "vjhg..." generally has no vowel and should not
    # silently become product evidence. This remains permissive for normal
    # multilingual text and short brand names.
    latin_letters = re.findall(r"[a-zA-ZÀ-ÿ]", text)
    if len(latin_letters) >= 4 and not re.search(r"[aeiouy]", "".join(latin_letters).lower()):
        return False
    noise_candidate = len(text.split()) <= 2 and not any(separator in text for separator in (",", ";", "\n"))
    if noise_candidate and any(sequence in lower for sequence in ("asdf", "qwer", "zxcv", "hjkl", "jkl;", "qaz", "wsx")):
        return False
    compact_latin = "".join(latin_letters).lower()
    if noise_candidate and len(compact_latin) >= 7:
        # Random keyboard noise often repeats a rare consonant (for example
        # "jjxiujixozj"). Do not apply this to common vowels such as the
        # repeated 'a' in "ashwagandha".
        rare_repeats = sum(compact_latin.count(letter) for letter in "jqxz")
        if rare_repeats >= 3:
            return False
        consonants = re.findall(r"[bcdfghjklmnpqrstvwxyz]", compact_latin)
        if consonants and max(consonants.count(letter) for letter in set(consonants)) >= 4:
            return False
    if re.search(r"(.)\1{3,}", lower):
        return False
    return True


def plausible_product_name(message: str, extracted_name: str) -> bool:
    """Require a little product context for an unlabelled first chat message."""
    lower = message.strip().lower()
    if re.search(r"\b(?:product\s+name|product|called|named|created|developed|formulated|invented|made|launched|patent|trademark|design|gi)\b", lower):
        return True
    if len(extracted_name.split()) > 1:
        return True
    return any(term in extracted_name.lower() for term in (
        "ayur", "herbal", "oil", "cream", "lotion", "tablet", "capsule", "powder", "churna",
        "syrup", "soap", "gel", "paste", "ointment", "balsam", "beverage", "extract", "decoction",
        "granules", "ghee", "taila", "churna", "neem", "tulsi", "turmeric", "ashwagandha",
    ))


def extract_chat_details(message: str) -> dict:
    """Extract obvious details from a natural first message without an LLM."""
    lower = message.lower()
    extracted = {}
    direct_name_only = not re.search(
        r"\b(?:patent|trademark|trade\s+mark|design|gi|created|developed|formulated|invented|made|launched|want|need|new|proprietary|classical)\b",
        lower,
    )
    if any(word in lower for word in ("patent", "kappurimai", "पेटेंट")):
        extracted["ipr_type"] = "patent"
    elif "trademark" in lower or "trade mark" in lower or "brand" in lower:
        extracted["ipr_type"] = "trademark"
    elif "design" in lower:
        extracted["ipr_type"] = "design"
    elif re.search(r"\bgi\b|geographical indication", lower):
        extracted["ipr_type"] = "gi"
    if "international" in lower or "global" in lower:
        extracted["jurisdiction"] = "international"
    elif "india" in lower:
        extracted["jurisdiction"] = "india"
    if "new" in lower or "proprietary" in lower:
        extracted["new_formulation"] = "yes"
    if not direct_name_only:
        form_match = re.search(r"\b(tablet|capsule|cream|lotion|powder|oil|paste|ointment|balsam|beverage|drink|soap|gel|syrup|decoction|granules|ghee|taila|churna)\b", lower)
        if form_match:
            extracted["product_form"] = form_match.group(1)
        if any(word in lower for word in ("skin", "hair", "topical", "cosmetic", "lotion", "cream")):
            extracted["intended_use"] = "cosmetic or topical use"
    # Natural request example: "I want to get a patent for my new herbal oil".
    # The request itself is not the product name; retain only "herbal oil".
    request_name = re.search(
        r"\b(?:patent|trademark|trade\s+mark|design|gi)\b\s+(?:for\s+)?(?:my|the)?\s*(?:new|proprietary|classical)?\s*([a-z][a-z0-9&/\-]*(?:\s+[a-z0-9&/\-]+){0,8})\s*[.!?]*$",
        message,
        re.IGNORECASE,
    )
    if request_name:
        extracted["product_name"] = request_name.group(1).strip()
        return extracted

    labelled_name = re.search(
        r"\b(?:product\s+name|product)\s+(?:(?:is|called|named)\s+)?(.+?)\s*[.!?]*$|\b(?:called|named)\s+(.+?)\s*[.!?]*$",
        message,
        re.IGNORECASE,
    )
    if labelled_name:
        candidate = next((value for value in labelled_name.groups() if value), "").strip(" ,.-")
        if candidate:
            extracted["product_name"] = candidate
            return extracted

    created_name = re.search(
        r"\b(?:created|developed|formulated|invented|made|launched)\s+(?:a|an|the)?\s*(?:new|proprietary|classical)?\s*(?:ayurvedic|ayurveda)?\s*(.+?)\s*(?:\band\s+(?:i|we)\s+want\b|\bfor\s+(?:a\s+)?patent\b|\bto\s+(?:get\s+)?(?:a\s+)?patent\b|[.!?]|$)",
        message,
        re.IGNORECASE,
    )
    if created_name:
        candidate = created_name.group(1).strip(" ,.-")
        if candidate:
            extracted["product_name"] = candidate
            return extracted

    name_match = re.search(r"(?:product\s+name|product|called|named)\s+(?:is\s+)?(.+)$", message, re.IGNORECASE)
    if name_match:
        name = re.sub(r"[.!?]+$", "", name_match.group(1)).strip()
        name = re.sub(r"^(?:is|called|named)\s+", "", name, flags=re.IGNORECASE)
        if name:
            extracted["product_name"] = name
    elif message.strip() and not any(phrase in lower for phrase in ("i want", "i need", "i created", "i developed", "i formulated", "i made", "i launched")):
        extracted["product_name"] = message.strip()
    return extracted


def chat_assessment(state: dict, language: str) -> dict:
    defaults = {
        "classical_source": "unknown", "new_formulation": "unknown",
        "biological_resource": "unknown", "associated_tk": "unknown",
        "technical_innovation": "unknown", "publicly_disclosed": "unknown",
        "trademark_distinctive": "unknown", "visual_design_new": "unknown",
        "geographical_link": "unknown", "applicant_indian": "unknown",
        "abs_permission": "unknown", "language": language,
    }
    payload = dict(defaults)
    payload.update(state)
    return assess(AssessmentRequest(**payload))


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": app.version}


@app.get("/api/languages")
def languages() -> dict:
    return {"languages": supported_languages()}


@app.get("/api/legal-sources")
def legal_sources(jurisdiction: str = "india") -> dict:
    """Return the registered legal sources available to the future RAG pipeline."""
    sources = load_registry(jurisdiction)
    return {"count": len(sources), "sources": sources}


@app.get("/api/legal-search")
def legal_search(q: str, limit: int = 5, jurisdiction: str = "india") -> dict:
    """Search indexed local legal text and return citation-ready chunks."""
    limit = max(1, min(limit, 20))
    results = search_chunks(q, limit, jurisdiction=jurisdiction)
    return {"query": q, "count": len(results), "results": results}


@app.get("/api/official-search-links")
def official_search_links(jurisdiction: str = "india", ipr_type: str = "patent") -> dict:
    """Return official registries without implying that an external search was completed."""
    item = AssessmentRequest(
        product_name="product", product_form="form", intended_use="use", ingredients="ingredients",
        classical_source="unknown", new_formulation="unknown", biological_resource="unknown",
        associated_tk="unknown", jurisdiction=jurisdiction if jurisdiction in {"india", "international"} else "india",
        ipr_type=ipr_type if ipr_type in {"patent", "trademark", "design", "gi"} else "patent",
    )
    return official_search_targets(item, "product")


@app.post("/api/chat")
def chat(item: ChatRequest) -> dict:
    """Small local conversation layer that feeds the existing assessment engine."""
    state = dict(item.state or {})
    extracted_first = False
    if not state and item.message.strip().lower() not in {"start", "hi", "hello", "restart", "new assessment"}:
        state.update(extract_chat_details(item.message))
        extracted_first = True
    field = next((name for name, _ in CHAT_FIELDS if name not in state), None)
    if item.message.strip().lower() in {"start", "hi", "hello", "restart", "new assessment"} and not state:
        state = {}
        field = CHAT_FIELDS[0][0]
    elif field is not None and not extracted_first:
        if not valid_chat_answer(field, item.message):
            return {
                "complete": False,
                "state": state,
                "next_field": field,
                "reply": "I couldn't understand that answer. Please provide a meaningful response for this question and try again.",
            }
        state[field] = chat_value(field, item.message)

    if extracted_first and (
        "product_name" not in state
        or not valid_chat_answer("product_name", state["product_name"])
        or not plausible_product_name(item.message, state["product_name"])
    ):
        return {
            "complete": False,
            "state": {},
            "next_field": "product_name",
            "reply": "That looks like a question rather than a product name. Please enter the product name, for example 'Ayurvedic Neem Paste', 'Herbal Oil', or 'Ashwagandha Tablet'.",
        }

    next_field = next(((name, prompt) for name, prompt in CHAT_FIELDS if name not in state), None)
    if next_field:
        return {
            "complete": False,
            "state": state,
            "next_field": next_field[0],
            "reply": next_field[1],
        }
    assessment = chat_assessment(state, item.language)
    return {
        "complete": True,
        "state": state,
        "reply": "",
        "assessment": assessment,
    }


@app.post("/api/assess")
def assess(item: AssessmentRequest) -> dict:
    category, category_reason = classify_product(item)
    source_ids, applicable_sources = pathway_sources(category, item.ipr_type, item.jurisdiction)
    rule_results = evaluate_rules(item, item.jurisdiction)
    rule_results.insert(0, product_profile_check(item, category))
    chemical_warning = chemical_safety_check(item)
    if chemical_warning:
        rule_results.insert(1, chemical_warning)
    if item.jurisdiction == "india":
        route_rule = india_route_check(item, category)
        route_rule["source_ids"] = [source_id.strip() for source_id in route_rule.get("source", "").split(";") if source_id.strip()]
        rule_results.append(route_rule)
        rule_results.append(india_evidence_check(item))
        try:
            registered = json.loads(LEGAL_REGISTRY.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            registered = []
        indexed_ids = {chunk.get("document_id") for chunk in load_chunks()}
        route_sources = [
            source for source in registered
            if source.get("document_id") in set(route_rule["source_ids"]) and source.get("document_id") in indexed_ids
        ]
        known_source_ids = {source.get("document_id") for source in applicable_sources}
        applicable_sources.extend(source for source in route_sources if source.get("document_id") not in known_source_ids)
        source_ids = list(dict.fromkeys(source_ids + route_rule["source_ids"]))
    retrieval_query = " ".join([
        item.ipr_type,
        item.jurisdiction,
        category,
        item.intended_use,
        item.ingredients,
        "traditional knowledge" if item.associated_tk == "yes" else "",
        "access benefit sharing" if item.biological_resource == "yes" else "",
    ])
    retrieved_sources = search_chunks(retrieval_query, limit=5, jurisdiction=item.jurisdiction)
    unresolved = sum(rule["status"] in {"needs_review", "action_required", "attention"} for rule in rule_results)
    evidence_incomplete = any(rule["rule_id"] == "IND-EVIDENCE-COMPLETENESS-01" and rule["status"] == "needs_review" for rule in rule_results)
    confidence = "low" if category == "requires_expert_classification" or not retrieved_sources or evidence_incomplete else ("medium" if unresolved else "high")
    summary = {"preliminarily_supported": 0, "attention": 0, "action_required": 0, "needs_review": 0}
    for rule in rule_results:
        summary[rule["status"]] = summary.get(rule["status"], 0) + 1
    pathway = build_pathway_summary(item, category, rule_results)
    overall_assessment = (
        "Needs further verification"
        if unresolved or evidence_incomplete or category == "requires_expert_classification"
        else "Preliminarily supported; formal verification is still required"
    )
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
        "overall_assessment": overall_assessment,
        "pathway_summary": pathway,
        "confidence": confidence,
        "recommendation": "Consult an IP facilitator before filing or making commercial/regulatory decisions.",
        "official_search": official_search_targets(item, category),
        "translation": translation,
        "retrieval": {
            "status": "ready" if retrieved_sources else "pending",
            "query": retrieval_query,
            "message": "Matching local legal passages are shown below." if retrieved_sources else "Official legal documents have not yet been indexed. This MVP provides structured preliminary routing only.",
            "sources": retrieved_sources,
        },
    }


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
