"""
Document parsers for different file formats.
Extracts raw text and structural information from documents.
"""

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ParseResult:
    """Standardized output from any parser."""

    __slots__ = ("pages", "metadata", "page_count", "full_text")

    def __init__(self, pages: list[dict], metadata: dict, page_count: int):
        self.pages = pages  # [{'page_number': int, 'text': str, 'blocks': list}, ...]
        self.metadata = metadata
        self.page_count = page_count
        self.full_text = "\n\n".join(p["text"] for p in pages if p.get("text"))


class BaseParser(ABC):
    """Abstract base for all document parsers."""

    @abstractmethod
    def parse(self, file_path: str) -> ParseResult:
        raise NotImplementedError

    @abstractmethod
    def supports(self, file_extension: str) -> bool:
        raise NotImplementedError


class PDFParser(BaseParser):
    """
    Parse PDFs using PyMuPDF (fitz).
    Handles multi-column layouts, extracts text blocks with positional data,
    and pulls PDF metadata.
    """

    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in (".pdf",)

    def parse(self, file_path: str) -> ParseResult:
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        pages = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            # Extract text using the "text" method for clean output
            text = page.get_text("text")

            # Extract block-level info for structural analysis
            blocks = []
            text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            for block in text_dict.get("blocks", []):
                if block.get("type") == 0:  # Text block
                    block_text = ""
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            block_text += span.get("text", "")
                        block_text += "\n"
                    blocks.append({
                        "text": block_text.strip(),
                        "bbox": block.get("bbox"),
                        "type": "text",
                    })
                elif block.get("type") == 1:  # Image block
                    blocks.append({
                        "text": "[IMAGE]",
                        "bbox": block.get("bbox"),
                        "type": "image",
                    })

            pages.append({
                "page_number": page_num + 1,
                "text": text.strip(),
                "blocks": blocks,
            })

        # Extract PDF-level metadata
        pdf_meta = doc.metadata or {}
        metadata = {
            "title": pdf_meta.get("title", ""),
            "author": pdf_meta.get("author", ""),
            "subject": pdf_meta.get("subject", ""),
            "keywords": pdf_meta.get("keywords", ""),
            "creator": pdf_meta.get("creator", ""),
            "producer": pdf_meta.get("producer", ""),
            "creation_date": pdf_meta.get("creationDate", ""),
            "modification_date": pdf_meta.get("modDate", ""),
            "format": pdf_meta.get("format", ""),
            "page_count": len(doc),
        }

        doc.close()
        logger.info(f"Parsed PDF: {file_path} — {len(pages)} pages")

        return ParseResult(pages=pages, metadata=metadata, page_count=len(pages))


class TextParser(BaseParser):
    """Parse plain text and Markdown files."""

    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in (".txt", ".text", ".md", ".markdown", ".rst")

    def parse(self, file_path: str) -> ParseResult:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        # Treat the entire file as one "page"
        pages = [{
            "page_number": 1,
            "text": content.strip(),
            "blocks": [{"text": content.strip(), "type": "text"}],
        }]

        metadata = {
            "title": Path(file_path).stem,
            "format": Path(file_path).suffix.lstrip("."),
        }

        logger.info(f"Parsed text file: {file_path} — {len(content)} chars")
        return ParseResult(pages=pages, metadata=metadata, page_count=1)


class HTMLParser(BaseParser):
    """Parse HTML files and web-scraped content using BeautifulSoup."""

    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in (".html", ".htm")

    def parse(self, file_path: str) -> ParseResult:
        from bs4 import BeautifulSoup

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw_html = f.read()

        soup = BeautifulSoup(raw_html, "lxml")

        # Extract title
        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else Path(file_path).stem

        # Extract meta description
        meta_desc = ""
        meta_tag = soup.find("meta", attrs={"name": "description"})
        if meta_tag:
            meta_desc = meta_tag.get("content", "")

        # Extract meta author
        meta_author = ""
        author_tag = soup.find("meta", attrs={"name": "author"})
        if author_tag:
            meta_author = author_tag.get("content", "")

        # Remove non-content elements
        for tag in soup.find_all(
            ["script", "style", "nav", "footer", "header", "aside",
             "iframe", "noscript", "form"]
        ):
            tag.decompose()

        # Try to get main content area first
        main = soup.find("main") or soup.find("article") or soup.find("body")
        if main is None:
            main = soup

        text = main.get_text(separator="\n", strip=True)

        pages = [{
            "page_number": 1,
            "text": text,
            "blocks": [{"text": text, "type": "text"}],
        }]

        metadata = {
            "title": title,
            "author": meta_author,
            "description": meta_desc,
            "format": "html",
        }

        logger.info(f"Parsed HTML: {file_path} — {len(text)} chars")
        return ParseResult(pages=pages, metadata=metadata, page_count=1)


# ── Parser Registry ────────────────────────────────────────────


PARSERS: list[BaseParser] = [PDFParser(), TextParser(), HTMLParser()]


def get_parser(file_path: str) -> BaseParser:
    """Return the appropriate parser for a given file path."""
    ext = os.path.splitext(file_path)[1].lower()
    for parser in PARSERS:
        if parser.supports(ext):
            return parser
    raise ValueError(f"No parser available for file extension: {ext}")
