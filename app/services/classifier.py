import os
from functools import lru_cache

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

from app.extraction.schema import CVData

load_dotenv()

CATEGORIES = {
    "Software Developer": "Software developer or programmer who builds web, backend, frontend and mobile applications using Python, Java, PHP, JavaScript, Laravel, React, Next.js, Express and REST APIs, and works with databases, HTML and CSS. Pengembang perangkat lunak, pemrogram.",
    "Data Analyst": "Data analyst or data scientist who analyses data with SQL, Excel, Power BI and Tableau, builds reports and dashboards, applies statistics and machine learning. Analis data.",
    "Digital Marketing": "Digital marketing specialist who runs social media, SEO, advertising and content campaigns, builds the brand and supports sales and promotion. Pemasaran digital.",
    "Human Resource": "Human resource officer who handles recruitment, hiring, payroll, employee relations, training and talent management. Sumber daya manusia, rekrutmen, penggajian.",
    "IT Support & Networking": "IT support or network technician who installs and maintains LAN and WAN networks, fiber optics, Cisco equipment and servers, administers systems and runs a helpdesk. Teknisi jaringan, dukungan IT.",
    "Engineering (Mechanical/Civil)": "Mechanical, civil or industrial engineer who works on maintenance, welding, piping, HVAC, construction sites, structural design, AutoCAD, manufacturing and quality control. Teknik mesin, teknik sipil, perawatan mesin, konstruksi.",
    "Project Management": "Project manager or coordinator who plans projects, controls budgets and timelines, manages stakeholders and leads teams and operations. Manajer proyek, koordinator proyek.",
}

THRESHOLD = 0.3

@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"))

def cv_chunks(cv: CVData) -> list[str]:
    chunks = []
    if cv.personal_info.headline:
        chunks.append(cv.personal_info.headline)
    if cv.skills:
        chunks.append(", ".join(cv.skills[:30]))
    for elementExperiences in cv.experience:
        chunks.append(f"{elementExperiences.title or ''}. " + " ".join(elementExperiences.responsibilities[:3]))
    for elementEducation in cv.education:
        chunks.append(f"{elementEducation.degree or ''} {elementEducation.field_of_study or ''}")
    for elementProject in cv.projects:
        chunks.append(f"{elementProject.name or ''}. {elementProject.description or ''}")
    for elementCertification in cv.certifications:
        chunks.append(elementCertification.name or "")
    return [c.strip() for c in chunks if len(c.strip()) > 3]
    
def classify(cv: CVData, threshold: float = THRESHOLD) -> dict:
    chunks = cv_chunks(cv)
    if not chunks:
        return {"categories": "Unclassified", "score": 0.0, "ranking": []}
    model = _model()
    chunk_vec = model.encode(chunks, normalize_embeddings=True, convert_to_tensor=True)
    cat_vecs = model.encode(list(CATEGORIES.values()), normalize_embeddings=True)
    
    sims = util.cos_sim(chunk_vec, cat_vecs)
    k = min(3, len(chunks))
    scores = sims.topk(k, dim=0).values.mean(dim=0).tolist()
    ranking = sorted(zip(CATEGORIES, scores), key=lambda x: -x[1])
    best, best_score = ranking[0]
    return {
        "category": best if best_score >= threshold else "unclassified",
        "score": round(best_score, 3),
        "ranking": [{"category": c, "score": round(s,3)} for c, s in ranking[:3]]
    }