"""Create reusable CV chunks for both classification and RAG retrieval.

RAG chunks retain an independently verifiable quote when the extracted field
can be found in the original extracted CV text. Entry-level evidence (for
example, an employment date) is never reused as the quote for every
responsibility in that entry.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any

from app.extraction.schema import CVData


@dataclass
class CVChunk:
    chunk_id: str
    candidate_id: str | None
    source_file: str | None
    section: str
    text: str
    source_quote: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(_clean(item) for item in value if _clean(item))
    return re.sub(r"\s+", " ", str(value)).strip()


def _normalise_for_match(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip().casefold()


def _verified_quote(quote: str | None, raw_text: str | None) -> str | None:
    """Return quote only when it appears in the extracted source text."""
    quote = _clean(quote)
    if not quote or not raw_text:
        return None
    if _normalise_for_match(quote) in _normalise_for_match(raw_text):
        return quote
    return None


def _first_verified_quote(raw_text: str | None, *candidates: str | None) -> str | None:
    """Choose the first candidate that can be verified in the original text."""
    for candidate in candidates:
        verified = _verified_quote(candidate, raw_text)
        if verified:
            return verified
    return None


def build_cv_chunks(
    cv: CVData,
    candidate_id: str | None = None,
    raw_text: str | None = None,
    granular: bool = True,
    max_chunks: int = 200,
) -> list[CVChunk]:
    """Build CV chunks with section metadata and verified source quotes.

    ``granular=False`` preserves the broad grouping used by the original NLP
    classifier. ``granular=True`` creates smaller, requirement-oriented RAG
    chunks. Each responsibility/achievement gets its own evidence candidate.
    """
    chunks: list[CVChunk] = []
    source_file = _clean(getattr(cv, "source_file", None)) or None
    raw_text = raw_text or ""

    def add(
        chunk_id: str,
        section: str,
        text: str,
        quote: str | None = None,
        **metadata: Any,
    ) -> None:
        cleaned_text = _clean(text)
        if len(cleaned_text) < 4 or len(chunks) >= max_chunks:
            return

        # Never substitute a different field's evidence. A quote is only
        # attached when the quote supplied for this particular chunk matches
        # the original extracted CV text.
        verified_quote = _verified_quote(quote, raw_text)
        if verified_quote is None:
            verified_quote = _verified_quote(cleaned_text, raw_text)

        chunks.append(
            CVChunk(
                chunk_id=chunk_id,
                candidate_id=candidate_id,
                source_file=source_file,
                section=section,
                text=cleaned_text,
                source_quote=verified_quote,
                metadata=metadata,
            )
        )

    personal = getattr(cv, "personal_info", None)
    headline = _clean(getattr(personal, "headline", None)) if personal else ""
    if headline:
        add("headline-001", "headline", headline, headline)

    skills = [_clean(skill) for skill in (getattr(cv, "skills", []) or [])]
    skills = [skill for skill in skills if skill]
    if granular:
        for index, skill in enumerate(skills[:50], start=1):
            add(
                f"skill-{index:03d}",
                "skills",
                f"Skill: {skill}",
                quote=skill,
                skill=skill,
            )
    elif skills:
        add("skills-001", "skills", ", ".join(skills[:30]))

    for index, experience in enumerate(getattr(cv, "experience", []) or [], start=1):
        title = _clean(getattr(experience, "title", None))
        company = _clean(getattr(experience, "company", None))
        location = _clean(getattr(experience, "location", None))
        start_date = _clean(getattr(experience, "start_date", None))
        end_date = _clean(getattr(experience, "end_date", None))
        responsibilities = [
            _clean(item)
            for item in (getattr(experience, "responsibilities", []) or [])
            if _clean(item)
        ]
        achievements = [
            _clean(item)
            for item in (getattr(experience, "achievements", []) or [])
            if _clean(item)
        ]
        header = " | ".join(
            item for item in [title, company, location, start_date, end_date] if item
        )

        if granular:
            if header:
                overview_quote = _first_verified_quote(raw_text, title, company)
                add(
                    f"experience-{index:03d}-overview",
                    "experience",
                    f"Experience: {header}",
                    overview_quote,
                    entry_index=index,
                    item_type="overview",
                )
            for item_index, responsibility in enumerate(responsibilities, start=1):
                add(
                    f"experience-{index:03d}-responsibility-{item_index:03d}",
                    "experience",
                    f"Role: {title or 'Not specified'}. Responsibility: {responsibility}",
                    quote=responsibility,
                    entry_index=index,
                    item_type="responsibility",
                )
            for item_index, achievement in enumerate(achievements, start=1):
                add(
                    f"experience-{index:03d}-achievement-{item_index:03d}",
                    "experience",
                    f"Role: {title or 'Not specified'}. Achievement: {achievement}",
                    quote=achievement,
                    entry_index=index,
                    item_type="achievement",
                )
        else:
            text = f"{title}. " + " ".join(responsibilities[:3])
            add(
                f"experience-{index:03d}",
                "experience",
                text,
                _first_verified_quote(raw_text, title, *responsibilities[:3]),
                entry_index=index,
            )

    for index, education in enumerate(getattr(cv, "education", []) or [], start=1):
        institution = _clean(getattr(education, "institution", None))
        degree = _clean(getattr(education, "degree", None))
        field_of_study = _clean(getattr(education, "field_of_study", None))
        start_year = _clean(getattr(education, "start_year", None))
        end_year = _clean(getattr(education, "end_year", None))
        grade = _clean(getattr(education, "grade", None))
        if granular:
            text = " | ".join(
                item
                for item in [institution, degree, field_of_study, start_year, end_year, grade]
                if item
            )
        else:
            text = f"{degree} {field_of_study}".strip()
        education_quote = _first_verified_quote(
            raw_text, field_of_study, degree, institution
        )
        add(
            f"education-{index:03d}",
            "education",
            text,
            education_quote,
            entry_index=index,
        )

    for index, project in enumerate(getattr(cv, "projects", []) or [], start=1):
        name = _clean(getattr(project, "name", None))
        description = _clean(getattr(project, "description", None))
        duration = _clean(getattr(project, "duration", None))
        project_text = (
            f"Project: {name}. {description}. Duration: {duration}"
            if granular
            else f"{name}. {description}"
        )
        project_quote = _first_verified_quote(raw_text, description, name)
        add(
            f"project-{index:03d}",
            "projects",
            project_text,
            project_quote,
            entry_index=index,
        )

    for index, certification in enumerate(
        getattr(cv, "certifications", []) or [], start=1
    ):
        name = _clean(getattr(certification, "name", None))
        issuer = _clean(getattr(certification, "issuer", None))
        date = _clean(getattr(certification, "date", None))
        certification_text = (
            " | ".join(item for item in [name, issuer, date] if item)
            if granular
            else name
        )
        certification_quote = _first_verified_quote(raw_text, name, issuer)
        add(
            f"certification-{index:03d}",
            "certifications",
            certification_text,
            certification_quote,
            entry_index=index,
        )

    if granular:
        for index, language in enumerate(getattr(cv, "languages", []) or [], start=1):
            language_name = _clean(getattr(language, "language", None))
            proficiency = _clean(getattr(language, "proficiency", None))
            add(
                f"language-{index:03d}",
                "languages",
                f"Language: {language_name}. Proficiency: {proficiency}",
                quote=language_name,
                entry_index=index,
            )

        for index, achievement in enumerate(
            getattr(cv, "achievements", []) or [], start=1
        ):
            cleaned_achievement = _clean(achievement)
            add(
                f"achievement-{index:03d}",
                "achievements",
                f"Achievement: {cleaned_achievement}",
                quote=cleaned_achievement,
                entry_index=index,
            )

    return chunks


def build_classifier_chunks(cv: CVData) -> list[str]:
    """Compatibility wrapper preserving the original classifier chunk layout."""
    return [chunk.text for chunk in build_cv_chunks(cv, granular=False)]
