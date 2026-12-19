

from pypdf import PdfReader
import io
import logging


def extract_text_from_pdf(pdf_file):

    try:
        pdf_file.seek(0)

        pdf_bytes = pdf_file.read()

        if not pdf_bytes:
            raise ValueError("The uploaded PDF is empty.")

        reader = PdfReader(io.BytesIO(pdf_bytes))

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise ValueError(
                    "This PDF is password protected. Please upload an unlocked PDF."
                )

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):

            try:
                page_text = page.extract_text()

                if page_text and page_text.strip():
                    pages.append({
                        "filename": pdf_file.name,
                        "page": page_number,
                        "text": page_text.strip()
                    })

            except Exception:
                logging.exception(
                    "Error extracting page %s", page_number
                )

        if not pages:
            raise ValueError(
                "No readable text found. This may be a scanned PDF."
            )

        return pages

    except Exception as e:
        logging.exception("PDF processing failed")
        raise ValueError(f"PDF processing failed: {e}") from e
