"""Extract text from PDF and TXT files, keeping page numbers."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from utils.config import MAX_FILE_MB, SUPPORTED_EXTENSIONS


class DocumentError(Exception):
    """Raised when a file cannot be turned into text."""


@dataclass
class Page:
    page_number: int | None  # None for TXT files
    text: str


def load_document(name: str, data: bytes) -> list[Page]:
    """Return the pages of a document given its file name and raw bytes."""
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentError(f"{name}: only PDF and TXT files are supported.")
    if not data:
        raise DocumentError(f"{name}: the file is empty.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise DocumentError(f"{name}: larger than the {MAX_FILE_MB} MB limit.")

    pages = _load_pdf(name, data) if extension == ".pdf" else _load_txt(name, data)
    if not pages:
        raise DocumentError(
            f"{name}: no readable text found (scanned PDFs need OCR, which is not included).")
    return pages


def load_path(path: Path | str) -> list[Page]:
    path = Path(path)
    if not path.is_file():
        raise DocumentError(f"File not found: {path}")
    return load_document(path.name, path.read_bytes())


def _load_pdf(name: str, data: bytes) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"{name}: the PDF is password protected.")
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Page(number, text))
        return pages
    except DocumentError:
        raise
    except Exception as exc:  # pypdf raises many different types for bad files
        raise DocumentError(f"{name}: invalid or corrupted PDF ({exc}).") from exc


def _load_txt(name: str, data: bytes) -> list[Page]:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # Windows "Unicode" files
        encodings = ("utf-16",)
    elif b"\x00" in data:
        raise DocumentError(f"{name}: this looks like a binary file, not text.")
    else:
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            text = data.decode(encoding).strip()
            return [Page(None, text)] if text else []
        except UnicodeError:
            continue
    raise DocumentError(f"{name}: unsupported text encoding. Save the file as UTF-8.")
