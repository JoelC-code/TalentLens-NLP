"""Parse a job description into individual, searchable requirements.

The parser accepts both clean multi-line job descriptions and text that has
been flattened by a form or copy/paste operation. Section labels and the role
metadata are never returned as requirements.
"""

from dataclasses import dataclass
import re


@dataclass
class JobRequirement:
    requirement_id: str
    text: str


_BULLET_PREFIX = re.compile(r"^\s*(?:(?:[-*•▪◦‣])\s*|(?:\d{1,2}[.)])\s*)")
_INLINE_BULLET = re.compile(r"\s+(?=(?:[-*•▪◦‣]|\d{1,2}[.)])\s+)")
_HEADING_NAMES = (
    "requirements?", "qualifications?", "responsibilities", "what you will do",
    "what you'll do", "what we are looking for", "preferred qualifications",
    "nice to have", "about the role", "job description", "benefits", "perks",
    "required skills", "preferred skills", "skills", "technical skills",
    "required experience", "minimum qualifications", "must have", "tools",
    "technologies", "key responsibilities", "your responsibilities",
)
_HEADING = re.compile(
    r"^(?:" + "|".join(_HEADING_NAMES) + r")\s*:?$",
    re.IGNORECASE,
)
_HEADING_WITH_CONTENT = re.compile(
    r"^\s*(?:" + "|".join(_HEADING_NAMES) + r")\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
_SECTION_BOUNDARY = re.compile(
    r"(?i)\s+(?=(?:" + "|".join(sorted(_HEADING_NAMES, key=len, reverse=True)) + r")\s*(?::|$|[-*•▪◦‣]|\d{1,2}[.)]))"
)
_ROLE_METADATA = re.compile(r"^(?:(?:job\s+)?(?:position|title|role))\s*:", re.IGNORECASE)

# A bare role title is not a job requirement. It belongs in the position field.
_ROLE_WORDS = {
    "developer", "engineer", "analyst", "intern", "manager", "specialist",
    "officer", "technician", "administrator", "designer", "consultant",
    "coordinator", "programmer", "architect", "executive", "assistant",
    "director", "lead", "recruiter", "accountant", "operator",
}
_REQUIREMENT_CUES = re.compile(
    r"\b(experience|experienced|proficient|proficiency|knowledge|familiar|"
    r"familiarity|ability|able|skilled|skill|understanding|responsible|"
    r"responsibilities|develop|developing|manage|managing|build|building|"
    r"work|working|using|use|must|should|required|requirements?|"
    r"minimum|preferred|plus|strong|excellent|good|hands[- ]on|"
    r"menguasai|memiliki|mampu|berpengalaman|terbiasa|dapat)\b",
    re.IGNORECASE,
)


def _strip_bullet(value: str) -> str:
    value = _BULLET_PREFIX.sub("", value)
    return value.strip(" \t-–—:•▪◦‣,;")


def _is_role_title_only(value: str) -> bool:
    words = re.findall(r"[a-zA-Z]+", value.casefold())
    if not words or len(words) > 4:
        return False
    if _REQUIREMENT_CUES.search(value):
        return False
    return any(word in _ROLE_WORDS for word in words)


def _split_sentences(value: str) -> list[str]:
    """Split sentence-separated text without splitting decimal/version tokens."""
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", value.strip())


def _split_simple_skill_list(value: str) -> list[str]:
    """Split a bare comma list such as 'Python, SQL, Git' into requirements."""
    pieces = [piece.strip(" ,;.") for piece in re.split(r",|\band\b|\bdan\b", value, flags=re.I)]
    pieces = [piece for piece in pieces if len(piece) >= 3]
    if len(pieces) >= 2 and all(len(piece.split()) <= 5 for piece in pieces):
        return pieces
    return [value]


def _split_embedded_headings(line: str) -> list[str]:
    """Separate section headings accidentally joined to the previous bullet."""
    parts: list[str] = []
    cursor = 0
    for match in _SECTION_BOUNDARY.finditer(line):
        heading_match = re.match(
            r"(?:" + "|".join(sorted(_HEADING_NAMES, key=len, reverse=True)) + r")",
            line[match.end():],
            flags=re.IGNORECASE,
        )
        if not heading_match:
            continue

        heading = heading_match.group(0).casefold()
        previous_words = re.findall(r"[a-z]+", line[:match.start()].casefold())
        previous_word = previous_words[-1] if previous_words else ""
        # Do not split a compound heading such as "Technical Skills" into
        # the stray candidate word "Technical" plus a heading.
        compound_prefixes = {
            "skills": {"technical", "required", "preferred"},
            "qualifications": {"preferred", "minimum"},
            "responsibilities": {"key", "your"},
        }
        if previous_word in compound_prefixes.get(heading, set()):
            continue

        part = line[cursor:match.start()].strip()
        if part:
            parts.append(part)
        cursor = match.end()

    tail = line[cursor:].strip()
    if tail:
        parts.append(tail)
    return parts or [line.strip()]


def _clean_parser_artifact(value: str) -> str:
    """Remove a known copy/paste artifact without altering normal words."""
    value = value.strip()
    # Some form exports append a lone lowercase 'r' after the final full stop.
    # Only remove that exact '.r' ending; never trim the last character of a word.
    value = re.sub(r"\.\s*r$", ".", value)
    return value


def parse_job_requirements(
    job_description: str,
    max_requirements: int = 30,
) -> list[JobRequirement]:
    """Parse bullet, line, and sentence requirements from a job description.

    A bare role title (for example ``Web Developer`` or ``IT Intern``) is not
    treated as a requirement. The parser ignores ``Job Position: ...`` metadata,
    removes section headings, handles inline headings/bullets and assigns
    sequential IDs only after invalid lines have been filtered out.
    """
    if not job_description or not job_description.strip() or max_requirements < 1:
        return []

    normalized = job_description.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = [line.strip() for line in normalized.split("\n") if line.strip()]

    candidate_parts: list[str] = []
    saw_explicit_skills_heading = False

    for raw_line in raw_lines:
        # Copy/pasted form values sometimes place a section heading on the same
        # line as the previous item. Split it before applying heading filters.
        for section_line in _split_embedded_headings(raw_line):
            line = section_line.strip()
            if not line:
                continue

            # Position/title metadata is not itself a job requirement. If the
            # metadata line also contains a section heading it has already been
            # split above, so it is safe to discard this part.
            if _ROLE_METADATA.match(line):
                continue

            heading_match = _HEADING_WITH_CONTENT.match(line)
            if heading_match:
                heading = line.split(":", 1)[0].strip().casefold()
                saw_explicit_skills_heading = heading in {
                    "skills", "technical skills", "required skills", "preferred skills",
                    "tools", "technologies",
                }
                line = heading_match.group(1).strip()
            elif _HEADING.match(line.strip().rstrip(":")):
                if line.strip().rstrip(":").casefold() in {
                    "skills", "technical skills", "required skills", "preferred skills",
                    "tools", "technologies",
                }:
                    saw_explicit_skills_heading = True
                continue

            for inline_part in _INLINE_BULLET.split(line):
                cleaned = _clean_parser_artifact(_strip_bullet(inline_part))
                if not cleaned or _HEADING.match(cleaned):
                    continue
                if _ROLE_METADATA.match(cleaned):
                    continue
                candidate_parts.append(cleaned)

    # A single non-bulleted paragraph is often written as prose. Split its
    # sentences; a labelled skill list is split into individual skill terms.
    if len(candidate_parts) == 1:
        only = candidate_parts[0]
        if saw_explicit_skills_heading:
            candidate_parts = _split_simple_skill_list(only)
        elif ";" in only:
            candidate_parts = [part.strip() for part in only.split(";") if part.strip()]
        else:
            candidate_parts = _split_sentences(only)
            if len(candidate_parts) == 1 and "," in only and not _REQUIREMENT_CUES.search(only):
                candidate_parts = _split_simple_skill_list(only)

    cleaned_requirements: list[str] = []
    seen: set[str] = set()

    for part in candidate_parts:
        item = _clean_parser_artifact(_strip_bullet(part)).rstrip(" ,;:")
        if not item or _HEADING.match(item):
            continue
        if _ROLE_METADATA.match(item):
            continue
        if _is_role_title_only(item):
            continue
        if len(item) < 3:
            continue

        key = re.sub(r"\s+", " ", item).casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned_requirements.append(item)
        if len(cleaned_requirements) >= max_requirements:
            break

    return [
        JobRequirement(requirement_id=f"REQ-{index:03d}", text=text)
        for index, text in enumerate(cleaned_requirements, start=1)
    ]
