
from io import BytesIO
from pypdf import PdfReader
from docx import Document


def extract_pdf(file_bytes, filename):
    reader = PdfReader(BytesIO(file_bytes))
    documents = []

    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text,
                "source": filename,
                "page": index + 1
            })

    return documents


def extract_docx(file_bytes, filename):
    document = Document(BytesIO(file_bytes))

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    if not text.strip():
        return []

    return [{
        "text": text,
        "source": filename,
        "page": None
    }]


def extract_txt(file_bytes, filename):
    text = file_bytes.decode("utf-8")

    if not text.strip():
        return []

    return [{
        "text": text,
        "source": filename,
        "page": None
    }]


def load_document(file_bytes, filename):
    extension = filename.lower().split(".")[-1]

    if extension == "pdf":
        return extract_pdf(file_bytes, filename)

    elif extension == "docx":
        return extract_docx(file_bytes, filename)

    elif extension == "txt":
        return extract_txt(file_bytes, filename)

    else:
        raise ValueError("Unsupported file format")
