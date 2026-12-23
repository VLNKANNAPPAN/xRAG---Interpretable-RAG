"""Supported formats are UTF-8 TXT and text-based PDF. OCR and DOCX are not implemented."""

from pathlib import Path

from pypdf import PdfReader


def load_document(file_path):
    path = Path(file_path)
    if path.suffix.lower() == ".txt":
        with path.open(encoding="utf-8-sig", newline="") as source:
            segments = [{"text": source.read(), "page": 1}]
    elif path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF is not supported")
        if len(reader.pages) > 200:
            raise ValueError("PDF exceeds 200 pages")
        segments = [
            {"text": page.extract_text() or "", "page": i + 1}
            for i, page in enumerate(reader.pages)
        ]
    else:
        raise ValueError("Only PDF and TXT are supported")
    content = "\n".join(s["text"] for s in segments)
    if not content.strip():
        raise ValueError("No extractable text; scanned PDFs require OCR")
    return {
        "filename": path.name,
        "content": content,
        "segments": segments,
        "type": path.suffix.lower(),
    }
