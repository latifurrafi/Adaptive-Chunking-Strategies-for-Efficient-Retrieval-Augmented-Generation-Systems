"""Cheap, dependency-free text segmentation utilities.

These are deliberately lightweight (regex + rules) because LeanChunk's thesis is
that most of the useful chunking signal is available *without* expensive models.
"""
import re
from dataclasses import dataclass

# A sentence boundary: end punctuation followed by whitespace and a likely new start.
_SENT_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(\[])')
_WS = re.compile(r'\s+')


def split_paragraphs(text: str):
    """Split on blank lines (hard structural breaks)."""
    return [p.strip() for p in re.split(r'\n\s*\n', text or '') if p.strip()]


def split_sentences(text: str):
    """Split a paragraph into sentences (whitespace normalised)."""
    text = _WS.sub(' ', text or '').strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_BOUNDARY.split(text) if s.strip()]


def is_heading(paragraph: str) -> bool:
    """Heuristic: markdown headings, or short unpunctuated title-like lines."""
    p = paragraph.strip()
    if not p:
        return False
    if p.startswith('#') or re.match(r'^\d+(\.\d+)*\s+\S', p):
        return True
    words = p.split()
    return len(words) <= 8 and len(p) < 80 and not p.endswith(('.', '!', '?', ',', ';', ':'))


@dataclass
class Unit:
    """One sentence, tagged with cheap structural signals."""
    text: str
    para_start: bool   # first sentence of a paragraph (a structural boundary before it)
    heading: bool      # the sentence is (or starts) a heading


def segment(text: str):
    """Return the document as a flat list of Units carrying structural flags."""
    units = []
    for para in split_paragraphs(text):
        heading = is_heading(para)
        sents = split_sentences(para)
        if not sents:                       # heading-only lines still count as a unit
            sents = [para.strip()]
        for si, s in enumerate(sents):
            units.append(Unit(text=s, para_start=(si == 0), heading=(heading and si == 0)))
    return units


def sentences_of(text: str):
    """Flat list of sentences across all paragraphs."""
    return [u.text for u in segment(text)]


def ntokens(text: str) -> int:
    """Cheap whitespace token count used as a size/cost proxy."""
    return len(text.split())
