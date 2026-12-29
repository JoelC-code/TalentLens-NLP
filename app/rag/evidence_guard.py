"""Conservative checks for requirements that name a specific technical skill.

Embedding similarity is useful for finding candidate text, but it can return
related concepts (for example, spreadsheets for an SQL requirement). These
checks ensure that a retrieved chunk explicitly documents the named skill or
only earns partial credit when it documents a genuinely adjacent capability.
"""

import re


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip().casefold()


def _contains(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _is_action_context(text: str) -> bool:
    return _contains(
        r"\b(develop(?:ed|ing)?|build(?:s|ing)?|design(?:ed|ing)?|"
        r"implement(?:ed|ing)?|maintain(?:ed|ing)?|manage(?:d|ment|ing)?|"
        r"use(?:d|s|ing)?|work(?:ed|ing)?|create(?:d|ing)?|support(?:ed|ing)?|"
        r"mengelola|menggunakan|membuat|membangun|merancang|mengembangkan|"
        r"mengoperasikan|berkolaborasi|berkoordinasi|mendukung|memelihara)\b",
        text,
    )


def _skill_family(requirement: str) -> str | None:
    text = _normalise(requirement)
    if _contains(r"\b(rest|restful|api|apis|application programming interface)\b", text):
        return "rest_api" if _contains(r"\b(rest|restful)\b", text) else "api"
    if _contains(r"\bpython\b", text):
        return "python"
    if _contains(r"\bsql\b", text):
        return "sql"
    if _contains(r"\b(git|github|gitlab|bitbucket)\b", text):
        return "git"
    if _contains(r"\b(troubleshoot(?:ing)?|debug(?:ging)?|technical issues?)\b", text):
        return "troubleshooting"
    if _contains(r"\b(back[- ]?end|server[- ]side)\b", text):
        return "backend"
    if _contains(r"\b(database|dbms|data management)\b", text):
        return "database"
    if _contains(r"\b(development team|software team|engineering team)\b", text):
        return "development_team"
    if _contains(r"\b(web development|website development|web application|web app|website)\b", text):
        return "web_development"
    return None


def _classify_chunk(family: str, text: str) -> str:
    """Return full, partial or none for one evidence chunk."""
    value = _normalise(text)

    if family == "python":
        return "full" if _contains(r"\bpython\b", value) else "none"

    if family == "sql":
        return (
            "full"
            if _contains(r"\b(sql|mysql|postgres(?:ql)?|sqlite|mariadb|sql server|oracle database)\b", value)
            else "none"
        )

    if family == "git":
        # Git must appear as a named skill/tool. A GitHub URL alone is not
        # sufficient evidence of version-control use.
        if _contains(r"\bgit\b", value):
            return "full"
        if _contains(r"\b(github|gitlab|bitbucket)\b", value) and _contains(
            r"\b(commit|branch|repository|version control|push|pull)\b", value
        ):
            return "full"
        return "none"

    if family in {"rest_api", "api"}:
        has_api = _contains(r"\b(api|apis|application programming interface)\b", value)
        has_rest = _contains(r"\b(rest|restful)\b", value)
        if family == "api":
            return "full" if has_api else "none"
        if has_api and has_rest:
            return "full"
        if has_api or has_rest:
            return "partial"
        return "none"

    if family == "troubleshooting":
        direct = _contains(
            r"\b(troubleshoot(?:ed|ing)?|debug(?:ged|ging)?|diagnos(?:e|ed|ing)|"
            r"resolve(?:d|s|ing) (?:technical )?(?:issues?|problems?|errors?)|"
            r"fix(?:ed|ing)? (?:technical )?(?:issues?|problems?|errors?|bugs?)|"
            r"mengatasi masalah teknis|menyelesaikan masalah teknis|"
            r"memperbaiki (?:masalah|kendala|error)|pemecahan masalah)\b",
            value,
        )
        return "full" if direct else "none"

    if family == "backend":
        backend_specific = _contains(
            r"\b(back[- ]?end|server[- ]side|server side|backend application|sisi server)\b",
            value,
        )
        if backend_specific and (_is_action_context(value) or _contains(r"\bbackend\b", value)):
            return "full"
        adjacent_web = _contains(
            r"\b(website|web application|web app|web development|rest api|api development|"
            r"situs web|aplikasi web|pengembangan web|pembuatan web)\b",
            value,
        ) and _is_action_context(value)
        return "partial" if adjacent_web else "none"

    if family == "database":
        database_system = _contains(
            r"\b(database|dbms|mysql|postgres(?:ql)?|sqlite|mariadb|mongodb|oracle database|sql server)\b",
            value,
        )
        if database_system:
            return "full"
        spreadsheet = _contains(r"\b(google sheets|microsoft excel|excel|spreadsheet|lembar kerja)\b", value)
        if spreadsheet and _is_action_context(value):
            return "partial"
        return "none"

    if family == "development_team":
        has_development_team = _contains(
            r"\b(development team|software team|engineering team|software developers?|developers? team|"
            r"tim pengembang(?: perangkat lunak)?|tim pengembangan perangkat lunak|programmer team)\b",
            value,
        )
        collaboration = _contains(
            r"\b(collaborat(?:e|ed|ing|ion)|coordinat(?:e|ed|ing|ion)|work(?:ed|ing)? with|teamwork|"
            r"berkolaborasi|berkoordinasi|bekerja sama)\b",
            value,
        )
        return "full" if has_development_team and collaboration else "none"

    if family == "web_development":
        web_marker = _contains(
            r"\b(web development|website|web application|web app|html|css|javascript|react|vue|angular|laravel|php|"
            r"situs web|aplikasi web|pengembangan web|pembuatan web)\b",
            value,
        )
        return "full" if web_marker else "none"

    return "none"


def validate_selected_evidence(requirement: str, evidence_items: list[dict]) -> dict:
    """Filter evidence for a specific technical requirement.

    Returns ``strict=False`` for generic requirements that do not name a
    technical concept handled here. For strict requirements, unrelated chunks
    are removed, and only explicitly matching/adjacent chunks remain.
    """
    family = _skill_family(requirement)
    if family is None:
        return {"strict": False, "level": "full", "evidence": evidence_items, "reason": ""}

    classified = []
    for item in evidence_items:
        text = " ".join(
            str(item.get(field) or "") for field in ("text", "source_quote", "section")
        )
        level = _classify_chunk(family, text)
        if level != "none":
            classified.append((item, level))

    if not classified:
        return {
            "strict": True,
            "level": "none",
            "evidence": [],
            "reason": _reason_for_missing(family),
        }

    level = "full" if any(item_level == "full" for _, item_level in classified) else "partial"
    return {
        "strict": True,
        "level": level,
        "evidence": [item for item, _ in classified],
        "reason": _reason_for_level(family, level),
    }


def _reason_for_missing(family: str) -> str:
    reasons = {
        "python": "The retrieved CV text does not explicitly document Python programming.",
        "sql": "The retrieved CV text does not explicitly document SQL or an SQL database system. Spreadsheet tools are not treated as SQL evidence.",
        "git": "The retrieved CV text does not document Git or version-control use.",
        "rest_api": "The retrieved CV text does not explicitly document REST API development.",
        "api": "The retrieved CV text does not explicitly document API development.",
        "troubleshooting": "Operating technical equipment alone does not establish troubleshooting experience; the CV does not explicitly document diagnosing or resolving technical issues.",
        "backend": "The retrieved CV text does not document backend or server-side development, or a directly related application-development activity.",
        "database": "The retrieved CV text does not document a database system. Spreadsheet work alone is only adjacent data-handling experience when explicitly described.",
        "development_team": "The retrieved CV text does not document collaboration with a software or development team. General team or vendor coordination is not treated as software-team experience.",
        "web_development": "The retrieved CV text does not explicitly document web development or a related web technology.",
    }
    return reasons[family]


def _reason_for_level(family: str, level: str) -> str:
    if family == "backend" and level == "partial":
        return "The CV documents related website or application development, but does not specify backend or server-side implementation."
    if family == "database" and level == "partial":
        return "The CV documents spreadsheet-based data handling, but does not identify a database system or database operations."
    if family == "rest_api" and level == "partial":
        return "The CV mentions API- or REST-related work, but does not document both parts of REST API development."
    return "The retrieved CV evidence explicitly mentions this requirement or a directly related capability."
