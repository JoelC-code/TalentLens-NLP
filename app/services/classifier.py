"""CV category classifier, reusing the shared NLP/RAG chunk builder."""

from dotenv import load_dotenv
from sentence_transformers import util

from app.extraction.schema import CVData
from app.rag.chunker import build_classifier_chunks
from app.services.embedding_model import get_embedding_model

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


def cv_chunks(cv: CVData) -> list[str]:
    """Compatibility wrapper for the original classifier's chunk interface."""
    return build_classifier_chunks(cv)


def _model():
    return get_embedding_model()


def classify(cv: CVData, threshold: float = THRESHOLD) -> dict:
    chunks = cv_chunks(cv)
    if not chunks:
        return {"category": "Unclassified", "score": 0.0, "ranking": []}

    model = _model()
    chunk_vec = model.encode(
        chunks,
        normalize_embeddings=True,
        convert_to_tensor=True,
    )
    cat_vecs = model.encode(
        list(CATEGORIES.values()),
        normalize_embeddings=True,
        convert_to_tensor=True,
    )

    sims = util.cos_sim(chunk_vec, cat_vecs)
    k = min(3, len(chunks))
    scores = sims.topk(k, dim=0).values.mean(dim=0).tolist()
    ranking = sorted(zip(CATEGORIES, scores), key=lambda item: -item[1])
    best, best_score = ranking[0]

    return {
        "category": best if best_score >= threshold else "unclassified",
        "score": round(float(best_score), 3),
        "ranking": [
            {"category": category, "score": round(float(score), 3)}
            for category, score in ranking[:3]
        ],
    }
