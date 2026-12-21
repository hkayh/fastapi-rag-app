"""Text extraction from uploaded .txt, .md, and .pdf files."""

import io
from pypdf import PdfReader


class TextExtractionError(Exception):
    """Raised when text cannot be extracted from a file."""

    pass


class TextExtractorService:
    """Service responsible for extracting clean text from supported document types."""

    @staticmethod
    def extract_from_txt_or_md(file_bytes: bytes) -> str:
        """Decode plain text or markdown files using UTF-8, falling back to Latin-1."""
        try:
            return file_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            # Fallback for legacy text files with western encoding
            return file_bytes.decode("latin-1").strip()

    @staticmethod
    def extract_from_pdf(file_bytes: bytes) -> str:
        """Extract text from all pages of a PDF file using pypdf."""
        try:
            pdf_stream = io.BytesIO(file_bytes)
            reader = PdfReader(pdf_stream)

            extracted_pages: list[str] = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    extracted_pages.append(page_text.strip())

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
    def extract_text(cls, filename: str, file_bytes: bytes) -> str:
        """Dispatch extraction based on file extension."""
        extension = filename.lower().split(".")[-1] if "." in filename else ""

        if extension in ("txt", "md"):
            return cls.extract_from_txt_or_md(file_bytes)
        if extension == "pdf":
            return cls.extract_from_pdf(file_bytes)
        raise TextExtractionError(
            f"Unsupported file format: '.{extension}'. Supported: .txt, .md, .pdf"
        )
