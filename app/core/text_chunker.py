"""Lightweight paragraph & sentence chunker for very long VoxCPM2 inputs."""

from __future__ import annotations

import re
from typing import List

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")


def split_text_chunks(text: str, max_chars: int = 1200) -> List[str]:
    """
    Return `[cleaned]` directly for normal inputs (preserving 100% single-pass VoxCPM2 output).
    Only splits at paragraph/sentence boundaries when `max_chars > 0` and `len(text) > max_chars`.
    """
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(cleaned) if p.strip()]
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(para) if s.strip()]
        current = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                words = sent.split()
                buf = ""
                for w in words:
                    cand = f"{buf} {w}".strip() if buf else w
                    if len(cand) <= max_chars:
                        buf = cand
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = w
                if buf:
                    chunks.append(buf)
                continue

            candidate = f"{current} {sent}".strip() if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sent
        if current:
            chunks.append(current)

    return chunks
