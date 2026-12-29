"""The current TalentLens CV schema; included unchanged for standalone add-on tests."""

from typing import Optional

from pydantic import BaseModel, Field


class Base(BaseModel):
    pass


class PersonalInfo(Base):
    name: Optional[str] = None
    headline: Optional[str] = None
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    location: Optional[str] = None
    links: list[str] = Field(default_factory=list)
    evidence: Optional[str] = None


class EducationBackground(Base):
    institution: Optional[str] = None
    degree: Optional[str] = None
    field_of_study: Optional[str] = None
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    grade: Optional[str] = None
    evidence: Optional[str] = None


class Experience(Base):
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    is_current: bool = False
    responsibilities: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    evidence: Optional[str] = None


class Language(Base):
    language: str
    proficiency: Optional[str] = None


class Certification(Base):
    name: Optional[str] = None
    issuer: Optional[str] = None
    date: Optional[str] = None
    evidence: Optional[str] = None


class Project(Base):
    name: Optional[str] = None
    description: Optional[str] = None
    duration: Optional[str] = None
    evidence: Optional[str] = None


class CVData(Base):
    source_file: Optional[str] = None
    personal_info: PersonalInfo = Field(default_factory=PersonalInfo)
    education: list[EducationBackground] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
