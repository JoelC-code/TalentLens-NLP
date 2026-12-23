# Ini bagiannya lumayan panjang jadi untuk detil kodenya sendiri saya sarankan belajar sendiri
# Tapi untuk kata kunci yang kalian ngak pernah nemu bakal saya jelasin
import re

from app.extraction.schema import CVData, Certification, EducationBackground, Experience, PersonalInfo, Language

# Pembantu untuk mengambil items
def get_items(sections: dict, name: str) -> list[str]:
    for key, value in sections.items():
        if key.lower() == name:
            if isinstance(value, str):
                return [l.strip() for l in value.splitlines() if l.strip()]
            return [str(v).strip() for v in value if str(v).strip()]
    return []

def unique(items):
    return list(dict.fromkeys(items))

# Mengambil label pada teks yang sudah di preproses seperti "FullNames:"
def labelled(items: list[str], pattern: str):
    for i, item in enumerate(items[:-1]):
        if re.fullmatch(pattern, item.rstrip(":. "), re.I):
            return items[i + 1]
    return None

# Tanggal

# Parsing tanggal
MONTH_RE = (r"jan(?:uari|uary)?|feb(?:ruari|ruary)?|mar(?:et|ch)?|apr(?:il)?|mei|may|"
            r"jun[ei]?|jul[iy]?|agu(?:stus)?|aug(?:ust)?|sep(?:t|tember)?|okt(?:ober)?|"
            r"oct(?:ober)?|nov(?:ember)?|des(?:ember)?|dec(?:ember)?")

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

MONTHS.update({"mei": 5, "agu": 8, "okt": 10, "des": 12})
DATE_RE = re.compile(rf"(?:\b({MONTH_RE})\.?\s*)?(?<!\d)((?:19|20)\d{{2}})(?!\d)", re.I)
CURRENT_RE = re.compile(r"\b(present|current|now|sekarang)\b|to\s*date|saat ini", re.I)

def parse_date_range(text: str):
    found = DATE_RE.findall(text)
    fmt = lambda m, y: f"{y}-{MONTHS[m[:3].lower()]:02d}" if m else y
    current = bool(CURRENT_RE.search(text))
    start = fmt(*found[0]) if found else None
    end = fmt(*found[-1]) if len(found) > 1 and not current else None
    return start, end, current

# Personal info
EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
PHONE = r"\+?\(?\d[\d ().-]{7,}\d"
LINK = r"(?:https?://)?(?:www\.)?(?:[\w-]+\.)+(?:com|dev|io|id|net|org|me|ai)(?![\w-])(?:/[\w./%-]*)?"

NAME_LABEL = r"full\s*names?|name|nama(?:\s*lengkap)?"
PHONE_LABEL = r"(?:telephone|phone|mobile|contact|telp|hp)\s*(?:no|number)?"
ADDR_LABEL = r"(?:postal\s*|home\s*)?address|location|alamat|domisili"

TITLE_WORDS = {"manager", "engineer", "developer", "analyst", "officer", "technician",
               "designer", "consultant", "administrator", "coordinator", "specialist",
               "architect", "director", "lead", "intern", "assistant", "scientist",
               "accountant", "programmer", "executive", "manajer", "staf"}
NOT_NAME = TITLE_WORDS | {"curriculum", "vitae", "resume", "cv"}

def words_in(line, vocabulary):
    return any(words in vocabulary for words in re.findall(r"[a-z]+", line.lower()))

def looks_like_name(line: str) -> bool:
    words = line.split()
    return (2 <= len(words) <= 4
            and all(re.fullmatch(r"[^\W\d_]+(?:['’.-][^\W\d_]+)*\.?", word) for word in words)
            and not words_in(line, NOT_NAME))
    
def extract_personal_data(sections: dict) -> PersonalInfo:
    header = get_items(sections, "header")
    scope = header + get_items(sections, "personal")
    text = "\n".join(scope)
    
    emails = unique(re.findall(EMAIL, text))
    
    phone = labelled(scope, PHONE_LABEL)
    if phone and len(re.sub(r"\D", "", phone)) >= 7:
        phones = [phone]
    else:
        lines = [l for l in scope if not re.search(r"p\.?\s?o\.?\s*box|postal|zip|kode\s*pos", l, re.I)]
        phones = unique(p.strip() for p in re.findall(PHONE, "\n".join(lines))
                        if 9 <= len(re.sub(r"\D", "", p)) <= 15)
        
    no_emails = re.sub(EMAIL, " ", text)
    links = unique(re.sub(r"^(https?://)?(www\.)?", "", l).rstrip("/.")
                    for l in re.findall(LINK, no_emails))
    name = labelled(scope, NAME_LABEL) or next((l for l in header if looks_like_name(l)), None)
    headline = next((l for l in header if words_in(l, TITLE_WORDS)), None)
        
    return PersonalInfo(name=name, headline=headline, emails=emails, phones=phones, location=labelled(scope, ADDR_LABEL), links=links)
    
# Skills extraction

def extract_skills(items: list[str]) -> list[str]:
    skills = []
    for item in items: 
        if re.search(r"[—-]", item):
            continue
        parts = [p.strip() for p in re.split(r"[,;|]", item) if p.strip()]
        parts = [p for p in parts if re.search(r"[A-Za-z]{2,}", p)]
        if any(len(p.split()) > 5 for p in parts):
            return []
        skills += parts
    return unique(skills)

LANG_RE = re.compile(r"([A-Z][a-z]+)\s*[—–-]\s*((?i:native|fluent|advanced|intermediate|basic|beginner|proficient|professional|conversational|elementary|fasih|mahir|dasar))")

def extract_language(items: list[str]) -> list[Language]:
    return [Language(language=lang, proficiency=level.capitalize())
            for lang, level in LANG_RE.findall(" ".join(items))]

# Things written in the CV
LABELS = "Date|Position|Employer|Duties|Institution|Course|Grade"
GLUE_LABELS = "Position|Employer|Duties|Institution|Course|Grade"

def tokens(items):
    for item in items:
        if re.fullmatch(rf"(?:{LABELS})\s*:?", item, re.I):
            yield "label", item.rstrip(": ").lower()
            continue
        glued = re.fullmatch(rf"(.+?)({GLUE_LABELS})", item)
        if glued:
            yield "text", glued.group(1).strip()
            yield "label", glued.group(2).lower()
        else:
            yield "text", item
            
def parse_blocks(items):
    blocks, block, label = [], None, None
    for kind, value in tokens(items):
        if kind == "label":
            if value == "date":
                block = {}
                blocks.append(block)
            if block is None:
                continue
            label = value
            block.setdefault(label, [])
        elif block is not None and label:
            block[label].append(value)
    return blocks

def one(block, key):
    return " ".join(block.get(key, [])).strip() or None

def merge_lines(lines):
    out = []
    for line in lines:
        if out and (line[0].islower() or re.search(r"(?:\b(?:and|or|for|of|with|using|to|in)|[,&])$", out[-1], re.I)):
            out[-1] += " " + line
        else:
            out.append(line)
    return out
# ----- DEGREES

LEVEL = (r"(?i:Bachelor|Master|Doctor(?:ate)?|Doktor|Associate|Diploma|Sarjana|Magister|"
         r"Higher\s+Secondary|Secondary|High\s+School|Intermediate|Certificate|SSLC|HSC|SSC)")

LEVEL_OF = (r"(?:\s+of\s+(?i:Science|Arts|Engineering|Technology|Commerce|Education|Laws|"
            r"Medicine|Business\s+Administration|Computer\s+Applications))?")

ABBR = (r"(?:B\.?\s?Sc|M\.?\s?Sc|B\.?\s?Tech|M\.?\s?Tech|B\.?\s?Eng|M\.?\s?Eng|"
        r"B\.?\s?Com|M\.?\s?Com|BBA|MBA|BCA|MCA|B\.?\s?E|M\.?\s?E|B\.?\s?A|M\.?\s?A|"
        r"(?i:Ph\.?\s?D)|S[123]|D[1-4])")

DEGREE_RE = re.compile(rf"(?<![A-Za-z])(?:{LEVEL}{LEVEL_OF}|{ABBR}\.?)(?![A-Za-z])")
FIELD_CUT = re.compile(r"\bfrom\b|\bat\b|\(|\)|\d|\||[–—]|\s-\s", re.I)

# ----- END OF DEGREE DATA

def parse_degree(text: str):
    m = DEGREE_RE.search(text or "")
    if not m:
        return None, None
    degree = m.group(0).strip(" ,")
    rest = re.sub(r"^[\s,:\-–]*(?i:in|of|dalam)?\s*", "", text[m.end():])
    field = FIELD_CUT.split(rest)[0].strip(" ,.-:")
    return degree, (field if len(re.findall(r"[A-Za-z]", field)) >=3 else None)

def to_experience(b) -> Experience:
    start, end, current = parse_date_range(one(b, "date") or "")
    company, _, location = (one(b, "employer") or "").rpartition(",")
    return Experience(title=one(b, "position"), company=one(b, "employer"), start_date=start, end_date=end, is_current=current, responsibilities=merge_lines(b.get("duties", [])))

def to_education(b) -> EducationBackground:
    years = re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", one(b, "date") or "")
    degree = field = None
    if m := DEGREE_RE.match(one(b, "course") or ""):
        degree, field = parse_degree(one(b, "course") or "")
    return EducationBackground(institution=one(b, "institution"), degree=degree, field_of_study=field, start_year=int(years[0]) if years else None, end_year=int(years[-1]) if len(years) > 1 else None, grade=one(b, "grade"))

def to_certification(b) -> Certification:
    start, _, _ = parse_date_range(one(b, "date") or "")
    return Certification(name=one(b, "course"), issuer=one(b, "institution"), date=start)

def extract_rules(sections: dict, source_file: str):
    return CVData(
        source_file=source_file,
        personal_info=extract_personal_data(sections),
        education=[to_education(b) for b in parse_blocks(get_items(sections, "education"))],
        experience=[to_experience(b) for b in parse_blocks(get_items(sections, "experience"))],
        skills=extract_skills(get_items(sections, "skills")),
        languages=extract_language(get_items(sections, "languages")),
        certifications=[to_certification(b) for b in parse_blocks(get_items(sections, "certifications"))]
    )