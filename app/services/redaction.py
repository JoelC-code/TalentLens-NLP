import re
from app.extraction.rule_based import EMAIL, PHONE

URL = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|(?:linkedin|github|gitlab|instagram|facebook|twitter)\.com/\S+",
    re.I
)

REFEREES = re.compile(r"(?im)(?:referees?|references?|referensi)\s*:?\s*$")

SENSITIVE_FIELD = re.compile(
    r"^\s*(?:"
    r"date\s+of\s+birth|dob|birth\s+date|"
    r"sex|gender|"
    r"marital(?:\s+status)?|"
    r"nationality|religion|agama|"
    r"father(?:'s)?\s+name|mother(?:'s)?\s+name|"
    r"passport(?:\s+(?:no|number))?|"
    r"(?:national\s+)?id(?:\s+(?:no|number|card))?|"
    r"nik|ktp|"
    r"ayah|ibu"
    r")\s*:?\s*(.*?)\s*$",
    re.I
)

ADDRESS_LABEL = re.compile(
    r"^\s*(?:current\s+)?(?:address|adress)\s*:?\s*",
    re.I
)

SECTION_HEADER = re.compile(
    r"(?i)^\s*(?:personal\s+profile|personal\s+data|"
    r"personal\s+details|personal\s+information|"
    r"career\s+objectives|objectives|"
    r"professional\s+qualification|academics|education|"
    r"experience|professional\s+experience|"
    r"skills|computer\s+knowledge|software\s+skills|"
    r"projects?|certifications|other\s+qualifications|"
    r"activities|achievements|strengths|declaration|"
    r"language\s+known|languages\s+known)\s*:?\s*$"
)

def _mask_phone(m):
    return "[PHONE]" if len(re.sub(r"\D", "", m.group(0))) >= 7 else m.group(0)

def redact(text: str, name: str | None = None, links: list[str] | None = None) -> str:
    cut = next((m.start() for m in REFEREES.finditer(text) if m.start() > len(text) * 0.5), None)
    if cut is not None:
        text = text[:cut] + "[REFEREES REMOVED]"
        
    text = re.sub(EMAIL, "[EMAIL]", text)
    text = re.sub(PHONE, _mask_phone, text)
    text = URL.sub("[LINK]", text)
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
        stripped = line.strip()
        if skip_address and SECTION_HEADER.match(stripped):
            skip_address = False
        
        if ADDRESS_LABEL.match(line):
            redacted_lines.append("[REMOVED]")
            skip_address = True
            i += 1
            continue
        
        if skip_address:
            i += 1
            continue
        
        match = SENSITIVE_FIELD.match(stripped)
        
        if match:
            redacted_lines.append("[REMOVED]")
            if not match.group(1).strip():
                i += 1
                if i < len(lines) and lines[i].strip() == ":":
                    i += 1
                if i < len(lines) and not SECTION_HEADER.match(lines[i].strip()):
                    i += 1
            else:
                i += 1
                
            continue
        redacted_lines.append(line)
        i += 1
        
    return "\n".join(redacted_lines)