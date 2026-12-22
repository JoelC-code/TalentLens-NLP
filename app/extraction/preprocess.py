import re
import sys
import unicodedata

from difflib import get_close_matches
from app.extraction import extractor

# Berisi semua kemungkinan header pada sebuah CV
SECTION_ALIASES = {
    "personal": ["personal information", "personal details", "personal profile", "personal data", "contact", "contact us", "data pribadi", "kontak"],
    "summary": ["summary", "professional summary", "profile", "career objective", "career objectives", "objective", "objectives", "purpose", "ringkasan", "profil", "tujuan karir"],
    "education": ["education", "educational background", "educational profile", "educational qualifications", "professional qualification", "academics", "academic background", "pendidikan", "riwayat pendidikan", "edukasi"],
    "experience": ["experience", "work experience", "work history", "relevant experience", "professional experience", "employment history", "industrial training", "pengalaman", "pengalaman kerja", "riwayat pekerjaan", "key roles and responsibilities"],
    "skills": ["skills", "key skills", "soft skills", "technical skills", "software skills", "computer skills", "computer knowledge", "expertise quality", "keterampilan", "keahlian", "kemampuan"],
    "certifications": ["certifications", "certification", "certificates", "professional trainings", "other qualifications", "sertifikasi", "sertifikat"],
    "projects": ["projects", "project", "mini project", "academic project", "relevant projects", "open source and tools", "proyek", "academic project", "proyek akademik"],
    "achievements": ["achievements", "awards", "publications", "prestasi", "activities and achievements"],
    "languages": ["languages", "language", "bahasa"],
    "other": ["declaration", "referees", "references", "area of interest", "areas of interest", "area(s) of interest","interests", "hobbies", "strengths", "pernyataan", "referensi", "minat"],
}

LIST_SECTION = {"skills", "languages", "other"}

#
ITEM_SPLIT = re.compile(r"\s*[,;|]\s*")

def _key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())

ALIAS_TO_SECTION = {
    _key(alias): section
    for section, aliases in SECTION_ALIASES.items()
    for alias in aliases
}

ALIAS_KEY = list(ALIAS_TO_SECTION)

def _lookup(text: str, fuzzy: bool):
    key = _key(text)
    if key in ALIAS_TO_SECTION:
        return ALIAS_TO_SECTION[key]
    if fuzzy and len(key) >= 8:
        close = get_close_matches(key, ALIAS_KEY, n=1, cutoff=0.9)
        if close:
            return ALIAS_TO_SECTION[close[0]]
    return None;

def looks_like_header(line: str) -> bool:
    return len(line.split()) <= 5 and (line.isupper() or line.istitle() or line.endswith(":"))

def correcting_header_cv(lines: list[str], i: int):
    line = lines[i]
    if len(line.split()) <= 5:
        section = _lookup(line, fuzzy=looks_like_header(line))
        if section:
            return section, 1
    if i + 1 < len(lines) and len(line.split()) <= 3 and len(lines[i + 1].split()) <= 3:
        section = _lookup(line + " " + lines[i + 1], fuzzy=False)
        if section:
            return section, 2
    return None

BULLET_TYPES = "•●▪■◦○➢➤✓*-"

def normalize_text(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    
    lines = []
    for eachLine in text.split("\n"):
        eachLine = eachLine.strip()
        eachLine = eachLine.lstrip(BULLET_TYPES + ": ").strip()
        if eachLine:
            lines.append(eachLine)
    return lines

def detect_header_cv(lines: list[str], i: int):
    line = lines[i]
    if len(line.split()) <= 5:
        section = ALIAS_TO_SECTION.get(_key(line))
        if section:
            return section, 1
    if i + 1 < len(lines) and len(line.split()) <= 3 and len(lines[i + 1].split()) <= 3:
        section = ALIAS_TO_SECTION.get(_key(line + " " + lines[i + 1]))
        if section:
            return section, 2
    return None

def split_items(lines: list[str]) -> list[str]:
    items = []
    for line in lines:
        items.extend(p.strip() for p in ITEM_SPLIT.split(line) if p.strip())
    return items

def split_section(text: str) -> dict[str, list[str]]:
    lines = normalize_text(text)
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    i = 0
    while i < len(lines):
        found = correcting_header_cv(lines, i)
        if found:
            current, consumed = found
            sections.setdefault(current, [])
            i += consumed
            continue
        sections[current].append(lines[i])
        i += 1
    return {
        name: split_items(body) if name in LIST_SECTION else body
        for name, body in sections.items() if body
    }

def find_unknown_headers(text: str) -> list[str]:
    lines = normalize_text(text)
    candidates = []
    for i, line in enumerate(lines):
        if detect_header_cv(lines, i):
            continue
        short = len(line.split()) <= 4
        if short and (line.isupper() or line.endswith(":")):
            candidates.append(line)
    return candidates

def preprocess(path: str) -> dict[str, list[str]]:
    return split_section(extractor.extract_text(path))

if __name__ == "__main__":
    raw = extractor.extract_text(sys.argv[1])
    for name, body in split_section(raw).items():
        print(f"\n#### {name} ({len(body)} items)\n" + "\n".join(body[:200]))
    print("\nUnmatched header candidates:", find_unknown_headers(raw))
    
