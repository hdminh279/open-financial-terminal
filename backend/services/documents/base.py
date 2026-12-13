"""Abstract base contract for document parser strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from backend.services.documents.contracts import DEFAULT_MAX_PAGES, ParsedDocument


class DocumentParserStrategy(ABC):
    """Abstract base contract for all document format parser strategies."""

    @abstractmethod
    def parse(
        self,
        data: bytes,
        filename: str,
        *,
        max_pages: int = DEFAULT_MAX_PAGES,
        enable_ocr: bool = True,
    ) -> ParsedDocument:
        """Parse raw document bytes into a uniform structured ParsedDocument."""
