"""Structure- and table-aware chunker preserving exact section_id and page_number."""

from __future__ import annotations

import re
import uuid
from functools import lru_cache

import tiktoken
from pydantic import BaseModel, ConfigDict, Field

from backend.services.documents.contracts import ParsedDocument

DEFAULT_CHUNK_MAX_TOKENS = 512
DEFAULT_CHUNK_OVERLAP_TOKENS = 64

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TABLE_SEP_RE = re.compile(r"^\|\s*[:\-]+\s*(\|\s*[:\-]+\s*)+\|?$")


class DocumentChunk(BaseModel):
    """Single indexed chunk derived from a ParsedDocument with full citation metadata."""

    model_config = ConfigDict(frozen=True)

    point_id: str
    doc_id: str
    user_id: str
    filename: str
    section_id: str
    section_title: str
    page_number: int | None = None
    chunk_index: int = Field(ge=0)
    token_count: int = Field(ge=1)
    text: str
    expires_at: int


@lru_cache(maxsize=1)
def _get_encoder() -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base with a fast whitespace fallback."""
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, int(len(text.split()) * 1.3))


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2


def _split_markdown_blocks(markdown: str) -> list[tuple[str, bool]]:
    """Split page Markdown into ordered (block_text, is_table) units."""
    lines = markdown.split("\n")
    blocks: list[tuple[str, bool]] = []
    para_buf: list[str] = []
    idx = 0

    def flush_para() -> None:
        text = "\n".join(para_buf).strip()
        para_buf.clear()
        if text:
            blocks.append((text, False))

    while idx < len(lines):
        line = lines[idx]
        if idx + 1 < len(lines) and _is_table_line(line) and _TABLE_SEP_RE.match(lines[idx + 1].strip()):
            flush_para()
            table_lines = [line.strip(), lines[idx + 1].strip()]
            idx += 2
            while idx < len(lines) and _is_table_line(lines[idx]):
                table_lines.append(lines[idx].strip())
                idx += 1
            blocks.append(("\n".join(table_lines), True))
            continue

        if not line.strip():
            flush_para()
        else:
            para_buf.append(line)
        idx += 1

    flush_para()
    return blocks


def _split_large_table(table_md: str, max_tokens: int) -> list[str]:
    """Split oversized Markdown tables by row groups while repeating header rows on every chunk."""
    lines = [ln for ln in table_md.split("\n") if ln.strip()]
    if len(lines) <= 2 or count_tokens(table_md) <= max_tokens:
        return [table_md]

    header = lines[:2]
    header_tokens = count_tokens("\n".join(header))
    chunks: list[str] = []
    current_rows: list[str] = []
    current_tokens = header_tokens

    for row in lines[2:]:
        row_tokens = count_tokens(row)
        if current_rows and current_tokens + row_tokens > max_tokens:
            chunks.append("\n".join([*header, *current_rows]))
            current_rows = [row]
            current_tokens = header_tokens + row_tokens
        else:
            current_rows.append(row)
            current_tokens += row_tokens

    if current_rows:
        chunks.append("\n".join([*header, *current_rows]))
    return chunks


def _split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split an oversized paragraph at sentence or token boundaries with overlap."""
    if count_tokens(text) <= max_tokens:
        return [text]

    sentences = _SENTENCE_SPLIT_RE.split(text)
    if len(sentences) > 1:
        parts: list[str] = []
        buf: list[str] = []
        buf_tokens = 0
        for sent in sentences:
            sent_tokens = count_tokens(sent)
            if sent_tokens > max_tokens:
                if buf:
                    parts.append(" ".join(buf))
                    buf, buf_tokens = [], 0
                parts.extend(_split_by_words(sent, max_tokens, overlap_tokens))
                continue
            if buf and buf_tokens + sent_tokens > max_tokens:
                parts.append(" ".join(buf))
                overlap_buf = _tail_by_tokens(buf, overlap_tokens)
                buf = [*overlap_buf, sent]
                buf_tokens = count_tokens(" ".join(buf))
            else:
                buf.append(sent)
                buf_tokens += sent_tokens
        if buf:
            parts.append(" ".join(buf))
        return parts

    return _split_by_words(text, max_tokens, overlap_tokens)


def _split_by_words(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, max_tokens - overlap_tokens)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_tokens)
        while end > start + 1 and count_tokens(" ".join(words[start:end])) > max_tokens:
            end -= max(1, (end - start) // 4)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(start + 1, end - min(overlap_tokens, max(1, step // 2)))
    return chunks


def _tail_by_tokens(items: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens <= 0 or not items:
        return []
    kept: list[str] = []
    total = 0
    for item in reversed(items):
        item_tokens = count_tokens(item)
        if kept and total + item_tokens > overlap_tokens:
            break
        kept.append(item)
        total += item_tokens
    kept.reverse()
    return kept


def _tail_text_overlap(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0 or not text.strip():
        return ""
    words = text.split()
    if len(words) <= overlap_tokens:
        return text.strip()
    snippet = " ".join(words[-overlap_tokens:])
    while count_tokens(snippet) > overlap_tokens and " " in snippet:
        snippet = snippet.split(" ", 1)[1]
    return snippet.strip()


def chunk_parsed_document(
    parsed_doc: ParsedDocument,
    *,
    user_id: str,
    doc_id: str,
    expires_at: int,
    max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[DocumentChunk]:
    """Chunk a ParsedDocument respecting section boundaries, exact page numbers, and Markdown tables."""
    chunks: list[DocumentChunk] = []
    chunk_index = 0

    def emit(section_id: str, section_title: str, page_number: int | None, text: str) -> None:
        nonlocal chunk_index
        cleaned = text.strip()
        if not cleaned:
            return
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"user_doc:{user_id}:{doc_id}:{chunk_index}"))
        chunks.append(
            DocumentChunk(
                point_id=point_id,
                doc_id=doc_id,
                user_id=user_id,
                filename=parsed_doc.filename,
                section_id=section_id,
                section_title=section_title,
                page_number=page_number,
                chunk_index=chunk_index,
                token_count=max(1, count_tokens(cleaned)),
                text=cleaned,
                expires_at=expires_at,
            )
        )
        chunk_index += 1

    for section in parsed_doc.sections:
        prev_overlap = ""
        for page in section.pages:
            if not page.markdown.strip():
                continue
            text_buf: list[str] = []
            buf_tokens = 0

            def flush_text(
                sec_id: str = section.section_id,
                sec_title: str = section.title,
                p_num: int | None = page.page_number,
                buf: list[str] = text_buf,
            ) -> None:
                nonlocal buf_tokens, prev_overlap
                if not buf:
                    return
                combined = "\n\n".join(buf).strip()
                emit(sec_id, sec_title, p_num, combined)
                prev_overlap = _tail_text_overlap(combined, overlap_tokens)
                buf.clear()
                buf_tokens = 0

            for block_text, is_table in _split_markdown_blocks(page.markdown):
                if is_table:
                    flush_text()
                    prev_overlap = ""
                    for table_chunk in _split_large_table(block_text, max_tokens):
                        emit(section.section_id, section.title, page.page_number, table_chunk)
                    continue

                for piece in _split_long_text(block_text, max_tokens, overlap_tokens):
                    piece_tokens = count_tokens(piece)
                    if not text_buf and prev_overlap and count_tokens(prev_overlap) + piece_tokens <= max_tokens:
                        text_buf.append(prev_overlap)
                        buf_tokens = count_tokens(prev_overlap)
                    elif text_buf and buf_tokens + piece_tokens > max_tokens:
                        flush_text()
                        if prev_overlap and count_tokens(prev_overlap) + piece_tokens <= max_tokens:
                            text_buf.append(prev_overlap)
                            buf_tokens = count_tokens(prev_overlap)
                    text_buf.append(piece)
                    buf_tokens += piece_tokens

            flush_text()

    return chunks
