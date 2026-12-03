from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    source: str
    text: str


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".rst"}:
        return Document(path.name, path.read_text(encoding="utf-8", errors="ignore"))
    if suffix == ".pdf":
        from pypdf import PdfReader  # optional dependency

        pages = [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
        return Document(path.name, "\n\n".join(pages))
    raise ValueError(f"unsupported file type: {path.suffix}")


def load_directory(directory: str | Path) -> list[Document]:
    root = Path(directory)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".txt", ".md", ".rst", ".pdf"})
    if not files:
        raise FileNotFoundError(f"no .txt/.md/.pdf files found in {root}")
    return [load_file(p) for p in files]
