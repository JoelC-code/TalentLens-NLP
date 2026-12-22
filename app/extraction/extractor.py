from pathlib import Path

import pymupdf
from docx import Document

# W = Penanda untuk konten dari file word yang digunakan, contoh paragraf (w:p), tab (w:tab) dan teks (w:t)
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
# MC = Penanda salinan duplikat yang disimpan word untuk setiap text box
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"

# Tag digunakan untuk membangun nama tag untuk pembaca XML seperti (W, "p") untuk mencari paragraf
def tag(namespace: str, name: str) -> str:
    return "{" + namespace + "}" + name

# Mengekstraksi teks dari file berformat PDF
def extract_cv_pdf_format(path: str) -> str:
    # with digunakan untuk memastikan bahwa CV bisa terbuka
    with pymupdf.open(path) as pdf:
        return "\n".join(str(page.get_text()) for page in pdf)
    
# Fallback digunakan jika sebuah terdapat salinan duplikat text box
def in_fallback(element) -> bool:
    return any(a.tag == tag(MC, "Fallback") for a in element.iterancestors())
    
# Mencari paragraf tempat sebuah teks berada, dengan naik ke tag diatasnya (ancestors)
def parent_paragraph(element):
    # Jadi for loop ini digunakan untuk naik ke tag atasnya dengan iterancestors
    for ancestor in element.iterancestors():
        if ancestor.tag == tag(W, "p"):
            return ancestor
    return None
    
# Menyusun ulang teks tiap paragraf dari potongan-potongan, hasilnya 1 string per baris di CV
def paragraphs_from_xml(root) -> list[str]:
    pieces = {}
    wanted = (tag(W, "t"), tag(W, "tab"), tag(W, "br"))
    for el in root.iter(*wanted):
        if in_fallback(el):
            continue
        if el.tag == tag(W, "tab") and el.getparent().tag != tag(W, "r"):
            continue
        paragraph = parent_paragraph(el)
        # Jika paragraf tidak memiliki parent, maka akan diskip
        if paragraph is None:
            continue
        if paragraph not in pieces:
            pieces[paragraph] = []
        if el.tag == tag(W, "t"):
            pieces[paragraph].append(el.text or "")
        elif el.tag == tag(W, "tab"):
            pieces[paragraph].append("\t")
        else:
            pieces[paragraph].append("\n")
    return ["".join(parts) for parts in pieces.values()]

# Extracting text from CV format with .docx
def extract_cv_docx_format(path: str) -> str:
    # Mengambil path dari dokumen yang terkirim
    doc = Document(path)
    # roots: bagian file yang dibaca, header baru body file
    roots = []
    for section in doc.sections:
        if not section.header.is_linked_to_previous:
            roots.append(section.header.part.element)
    roots.append(doc.element)
    lines = []
    for root in roots:
        lines.extend(paragraphs_from_xml(root))
    return "\n".join(lines)

# Self-explanatory, menentukan cara ekstraksi teks dengan 
def extract_text(path:str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        text = extract_cv_pdf_format(path)
    elif suffix == ".docx":
        text = extract_cv_docx_format(path)
    else:
        raise ValueError("Invalid CV format, send again with the format of PDF and DOCX")
    
    if not text.strip():
        raise ValueError("No text found, use OCR.")
    return text