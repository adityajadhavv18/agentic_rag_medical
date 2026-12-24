"""The four textbooks as whole PDFs, for the citation viewer (his choice, 2026-12-14: the full book, free paging,
no page limits; the viewer opens at the citation's pdf_page).

The PDFs are 29-291 MB, so the file is served with HTTP Range support (Starlette FileResponse): a PDF.js viewer
(react-pdf / pdfjs-dist, with the Authorization header in `httpHeaders`) fetches only the bytes of the pages the
student looks at, and the browser caches them. Login required.
"""

from functools import cache

import pymupdf
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse

from .. import agent_runner as AR
from ..auth import current_user_short
from ..config import REPO
from ..schemas import Book, BookOut

# current_user_short: the PDF viewer's many parallel range requests must not each hold a DB connection
router = APIRouter(prefix="/books", tags=["books"], dependencies=[Depends(current_user_short)])

CORPUS = REPO / "corpus"


def pdf_path(book: str):
    name = AR.runner.book_files.get(book)
    path = CORPUS / name if name else None
    if path is None or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Book not found")
    return path


@cache
def page_count(book: str) -> int:
    with pymupdf.open(pdf_path(book)) as doc:
        return doc.page_count


@router.get("", response_model=list[BookOut])
def list_books():
    return [BookOut(book=b, book_title=AR.BOOK_TITLES[b], pages=page_count(b), pdf_url=f"/books/{b}/pdf")
            for b in AR.BOOK_TITLES if b in AR.runner.book_files]


@router.get("/{book}/pdf", response_class=FileResponse)
@router.head("/{book}/pdf", response_class=FileResponse, include_in_schema=False)
def get_pdf(book: Book):
    return FileResponse(pdf_path(book), media_type="application/pdf", filename=f"{book}.pdf",
                        content_disposition_type="inline",
                        headers={"Cache-Control": "private, max-age=86400"})
