"""Split text into overlapping chunks on paragraph and sentence boundaries."""
from __future__ import annotations

import re

from utils.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Return chunks of at most `chunk_size` characters."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size.")

    chunks: list[str] = []
    current = ""
    for unit in _split_units(text, chunk_size):
        candidate = f"{current} {unit}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        # Start the next chunk with the end of the previous one (the overlap).
        tail = _tail(current, overlap)
        current = f"{tail} {unit}".strip()
        if len(current) > chunk_size:
            current = unit
    if current:
        chunks.append(current)
    return chunks


def _split_units(text: str, chunk_size: int) -> list[str]:
    """Break text into sentences; break over-long sentences into words."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.replace("\r", "")):
        paragraph = " ".join(paragraph.split())
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if not sentence:
                continue
            if len(sentence) <= chunk_size:
                units.append(sentence)
                continue
            piece = ""
            for word in sentence.split():
                while len(word) > chunk_size:  # e.g. a very long URL
                    if piece:
                        units.append(piece)
                        piece = ""
                    units.append(word[:chunk_size])
                    word = word[chunk_size:]
                if len(piece) + len(word) + 1 > chunk_size:
                    units.append(piece)
                    piece = word
                else:
                    piece = f"{piece} {word}".strip()
            if piece:
                units.append(piece)
    return units


def _tail(text: str, length: int) -> str:
    """Last `length` characters of text, starting at a word boundary."""
    if length == 0:
        return ""
    if len(text) <= length:
        return text
    start = len(text) - length
    if text[start - 1] != " ":
        space = text.find(" ", start)
        if space == -1:
            return ""
        start = space + 1
    return text[start:]
