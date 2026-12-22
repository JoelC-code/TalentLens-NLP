import re

from typing import Any
from app.extraction.llm_based import extract_llm
from app.extraction.rule_based import extract_rules
from app.extraction.schema import CVData
from app.services.redaction import redact

EMPTY = (None, "", [], False)
ENTRY_KEY = {"education": "institution", "experience": "title",
             "certifications": "name", "projects": "name"}
CONTACT_FIELDS = ("name", "emails", "phones", "links")

def same(a, b) -> bool:
    a = re.sub(r"\W", "", str(a or "").lower())
    b = re.sub(r"\W", "", str(b or "").lower())
    return bool(a and b and (a in b or b in a))

def merge_entries(rules: list[dict], llm: list[dict], key: str) -> list[dict]:
    result = [dict(e) for e in llm]
    for r in rules:
        match = next((e for e in result if same(e.get(key), r.get(key))), None)
        if match:
            match.update({k: v for k, v in r.items() if v not in EMPTY})
        elif r.get(key):
            result.append(r)
    return result

def extract_hybrid(sections: dict, raw_text: str, source_file: str) -> CVData:
    rules = extract_rules(sections, source_file).model_dump()
    info = rules["personal_info"]
    llm = extract_llm(redact(raw_text, info["name"], info["links"])).model_dump()
    
    out: dict[str, Any] = {"source_file": source_file}
    out["personal_info"] = {
        k: (v if k in CONTACT_FIELDS or v not in EMPTY else llm["personal_info"][k])
        for k, v in info.items()
    }
    
    for field, key in ENTRY_KEY.items():
        out[field] = merge_entries(rules[field], llm[field], key)
    for field in ("skills", "languages", "achievements"):
        out[field] = rules[field] or llm[field]
    return CVData(**out)