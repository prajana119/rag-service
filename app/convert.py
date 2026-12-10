"""Turn an uploaded file into Markdown text so it can be ingested.

Text formats are decoded directly. Office/PDF/web formats go through Microsoft's
`markitdown`. Anything else (images, audio, archives, binaries) is rejected with a
clear message rather than ingested as garbage.
"""
import io
import zipfile
from pathlib import Path

# Read as plain text (UTF-8, falling back to common Windows encodings).
TEXT_EXTENSIONS = {
    ".md", ".txt", ".csv", ".tsv", ".json", ".xml", ".yaml", ".yml", ".log",
    ".ini", ".rst", ".tex",
}
# Converted with markitdown.
CONVERTIBLE_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".epub",
}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | CONVERTIBLE_EXTENSIONS


class ConversionError(Exception):
    """The file could not be turned into usable text (message is user-facing)."""


def supported_list() -> str:
    return ", ".join(sorted(SUPPORTED_EXTENSIONS))


def _decode(data: bytes) -> str:
    # UTF-16 text (e.g. Notepad "Unicode") has a BOM and legitimately contains NULs.
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeError:
            pass
    if b"\x00" in data[:4096]:
        raise ConversionError("This looks like a binary file, not text.")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    raise ConversionError("Could not read the text encoding of this file.")


ZIP_FORMATS = {".docx", ".pptx", ".xlsx", ".epub"}


def _check_signature(ext: str, data: bytes) -> None:
    """Reject files whose contents don't match their extension.

    Without this, markitdown quietly falls back to treating a fake .docx as text.
    """
    if ext in ZIP_FORMATS and not zipfile.is_zipfile(io.BytesIO(data)):
        raise ConversionError(
            f"Could not read this {ext} file; it may be corrupted, password-protected, or not a real {ext} file."
        )
    if ext == ".pdf" and not data.lstrip()[:5] == b"%PDF-":
        raise ConversionError(
            "Could not read this .pdf file; it may be corrupted or not a real PDF."
        )


def stored_name(safe_filename: str) -> str:
    """Name the converted file is saved under (always .md or .txt).

    Native .md/.txt keep their name; everything else gets '.md' appended, so
    report.pdf and report.docx never overwrite each other.
    """
    suffix = Path(safe_filename).suffix.lower()
    return safe_filename if suffix in {".md", ".txt"} else safe_filename + ".md"


def convert_to_markdown(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ConversionError(
            f"'{ext or 'this file type'}' is not supported. Supported: {supported_list()}."
        )

    if ext in TEXT_EXTENSIONS:
        text = _decode(data)
        if ext == ".json":
            text = "```json\n" + text.strip() + "\n```"
    else:
        _check_signature(ext, data)
        try:
            from markitdown import MarkItDown

            result = MarkItDown().convert_stream(io.BytesIO(data), file_extension=ext)
            text = result.text_content or ""
        except ConversionError:
            raise
        except Exception as exc:
            raise ConversionError(
                f"Could not read this {ext} file; it may be corrupted or password-protected."
            ) from exc

    text = text.strip()
    if not text:
        raise ConversionError(
            "No text could be extracted. If this is a scanned PDF or image-only "
            "document, it needs OCR, which isn't supported yet."
        )
    return text
