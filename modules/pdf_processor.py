

from pypdf import PdfReader
import io


def extract_text_from_pdf(pdf_file):

    reader = PdfReader(io.BytesIO(pdf_file.read()))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text and page_text.strip():

            pages.append({
                "filename": pdf_file.name,
                "page": page_number,
                "text": page_text
            })

    return pages
