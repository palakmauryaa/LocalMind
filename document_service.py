from io import BytesIO
from pypdf import PdfReader


def extract_pdf(content: bytes):

    reader = PdfReader(BytesIO(content))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported")

    if len(reader.pages) > 200:
        raise ValueError("Maximum 200 pages allowed")

    pages = []

    for page_number, page in enumerate(
        reader.pages, start=1
    ):
        text = page.extract_text() or ""

        pages.append({
            "page": page_number,
            "text": text.strip()
        })

    if not any(page["text"] for page in pages):
        raise ValueError("No readable text found")

    return pages
def chunk_pages(pages, chunk_size=180, overlap=30):

    chunks = []

    for page in pages:

        words = page["text"].split()

        for start in range(
            0, len(words), chunk_size - overlap
        ):

            chunk = words[start:start + chunk_size]

            chunks.append({
                "page": page["page"],
                "text": " ".join(chunk)
            })

            if start + chunk_size >= len(words):
                break

    return chunks