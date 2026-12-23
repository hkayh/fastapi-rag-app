"""Text extraction from uploaded .txt, .md, and .pdf files."""

from __future__ import annotations

import io
from pypdf import PdfReader

from rag_app.schemas.document import MAX_DOCUMENT_CONTENT_LENGTH

MAX_PDF_PAGES = 500


class TextExtractionError(Exception):
    """Raised when text cannot be extracted from a file."""

    pass


class TextExtractorService:
    """Service responsible for extracting clean text from supported document types."""

    @staticmethod
    def extract_from_txt_or_md(file_bytes: bytes) -> str:
        """Decode plain text or markdown files using UTF-8, falling back to Latin-1."""
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            # Fallback for legacy text files with western encoding
            text = file_bytes.decode("latin-1")

        stripped = text.strip()
        if not stripped:
            raise TextExtractionError("The file contains no readable text.")
        return stripped

    @staticmethod
    def extract_from_pdf(
        file_bytes: bytes,
        *,
        max_chars: int | None = None,
        max_pages: int | None = None,
    ) -> str:
        """Extract text from all pages of a PDF file using pypdf."""
        if max_chars is None:
            max_chars = MAX_DOCUMENT_CONTENT_LENGTH
        if max_pages is None:
            max_pages = MAX_PDF_PAGES
        try:
            pdf_stream = io.BytesIO(file_bytes)
            reader = PdfReader(pdf_stream)

            extracted_pages: list[str] = []
            total_chars = 0
            page_count = 0
            for page in reader.pages:
                page_count += 1
                if page_count > max_pages:
                    raise TextExtractionError(
                        f"PDF exceeds maximum allowed page count of {max_pages}."
                    )
                page_text = page.extract_text()
                if not page_text:
                    continue
                stripped_page = page_text.strip()
                if not stripped_page:
                    continue
                separator_chars = 2 if extracted_pages else 0
                if total_chars + separator_chars + len(stripped_page) > max_chars:
                    raise TextExtractionError(
                        "Extracted document content exceeds the maximum allowed length."
                    )
                extracted_pages.append(stripped_page)
                total_chars += separator_chars + len(stripped_page)

            full_text = "\n\n".join(extracted_pages).strip()

            if not full_text:
                raise TextExtractionError(
                    "The PDF file was processed, but no readable text could be extracted. "
                    "It might contain scanned images without OCR."
                )

            return full_text
        except TextExtractionError:
            raise
        except Exception as exc:
            raise TextExtractionError(
                f"Failed to parse PDF document: {str(exc)}"
            ) from exc

    @classmethod
    def extract_text(
        cls,
        filename: str,
        file_bytes: bytes,
        *,
        max_chars: int | None = None,
        max_pages: int | None = None,
    ) -> str:
        """Dispatch extraction based on file extension."""
        extension = filename.lower().split(".")[-1] if "." in filename else ""

        if extension in ("txt", "md"):
            return cls.extract_from_txt_or_md(file_bytes)
        if extension == "pdf":
            return cls.extract_from_pdf(
                file_bytes,
                max_chars=max_chars,
                max_pages=max_pages,
            )
        raise TextExtractionError(
            f"Unsupported file format: '.{extension}'. Supported: .txt, .md, .pdf"
        )
