"""Load PDFs and split them into overlapping, page-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str   # file name
    page: int     # 1-based page number

    def to_dict(self) -> dict:
        return asdict(self)


def clean(text: str) -> str:
    text = text.replace("­", "")                # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)            # words broken across lines
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    """Split text into windows of `size` words that overlap by `overlap` words,
    so a sentence cut at a boundary still appears whole in one chunk."""
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]


def load_pdf(path: str | Path, size: int = 180, overlap: int = 40) -> list[Chunk]:
    path = Path(path)
    reader = PdfReader(str(path))
    chunks: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = clean(page.extract_text() or "")
        for piece in chunk_words(text, size, overlap):
            chunks.append(Chunk(piece, path.name, page_no))
    return chunks


def load_folder(folder: str | Path, **kw) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        chunks.extend(load_pdf(pdf, **kw))
    return chunks
