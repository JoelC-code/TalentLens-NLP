import re
from app.extraction.rule_based import EMAIL, PHONE

URL = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|(?:linkedin|github|gitlab|instagram|facebook|twitter)\.com/\S+",
    re.I
)

REFEREES = re.compile(r"(?im)(?:referees?|references?|referensi)\s*:?\s*$")

SENSITIVE_LINE = re.compile(r"p\.?\s?o\.?\s*box|passport|id\s*card|\bnik\b|\bktp\b|date of birth|father name|mother name|marital|nationality|religion|gender|agama|ayah|ibu|tanggal lahir", re.I)

ADDRESS_LABEL = re.compile(r"(?i)^\s*(?:current\s+)?address\s*:?\s*")

SECTION_HEADER = re.compile(
    r"(?i)^\s*(?:personal\s+data|personal\s+details|"
    r"personal\s+information|objectives|professional\s+"
    r"qualification|academics|education|experience|"
    r"professional\s+experience|skills|software\s+skills|"
    r"area\s+of\s+interest|projects?|certifications|"
    r"activities|achievements|strengths|declaration|"
    r"languages\s+known)\s*:?\s*$"
)

def _mask_phone(m):
    return "[PHONE]" if len(re.sub(r"\D", "", m.group(0))) >= 7 else m.group(0)

def redact(text: str, name: str | None = None, links: list[str] | None = None) -> str:
    cut = next((m.start() for m in REFEREES.finditer(text) if m.start() > len(text) * 0.5), None)
    if cut is not None:
        text = text[:cut] + "[REFEREES REMOVED]"
    text = re.sub(EMAIL, "[EMAIL]", text)
    text = re.sub(PHONE, _mask_phone, text)
    text = re.sub(URL, "[LINK]", text, flags=re.I)
    if name:
        text = re.sub(re.escape(name), "[NAME]", text, flags=re.I)
    for link in links or []:
        text = re.sub(re.escape(link), "LINK", text, flags=re.I)
        
    lines = text.splitlines()
    redacted_lines = []
    skip_address = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if skip_address and SECTION_HEADER.match(line):
            skip_address = False
        
        if ADDRESS_LABEL.match(line):
            redacted_lines.append("[REMOVED]")
            skip_address = True
            i += 1
            continue
        
        if skip_address:
            i += 1
            continue
        
        if SENSITIVE_LINE.search(line):
            redacted_lines.append("[REMOVED]")
            if ":" in line and not line.split(":", 1)[1].strip():
                if i + 1 < len(lines):
                    nxt = lines[i + 1].strip()
                    
                    if nxt and not SECTION_HEADER.match(nxt) and not SENSITIVE_LINE.search(nxt):
                        i += 2
                        continue
            i += 1
            continue
        redacted_lines.append(line)
        i += 1
        
    return "\n".join(redacted_lines)