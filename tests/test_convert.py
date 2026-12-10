"""Conversion tests use real generated files (PDF, DOCX, XLSX, PPTX), not mocks."""
import io
import zipfile

import pytest

from app.convert import ConversionError, convert_to_markdown, stored_name


def make_docx(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        z.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>",
        )
    return buf.getvalue()


def make_xlsx() -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Staff"
    ws.append(["Name", "City"])
    ws.append(["Asha", "Bangalore"])
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def make_pptx(text: str) -> bytes:
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Quarterly Plan"
    slide.placeholders[1].text = text
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 14 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return bytes(out)


def test_plain_text_and_markdown_pass_through():
    assert convert_to_markdown("a.txt", b"hello there") == "hello there"
    assert convert_to_markdown("a.md", "# T\n- x".encode()) == "# T\n- x"


def test_windows_encoding_fallback():
    assert "café" in convert_to_markdown("a.txt", "café".encode("cp1252"))


def test_json_is_fenced():
    out = convert_to_markdown("a.json", b'{"city": "Bangalore"}')
    assert out.startswith("```json") and "Bangalore" in out


def test_csv_html():
    assert "Bangalore" in convert_to_markdown("a.csv", b"name,city\nAsha,Bangalore")
    html = b"<html><body><h1>Rules</h1><p>Visitor parking is free.</p></body></html>"
    out = convert_to_markdown("a.html", html)
    assert "Rules" in out and "Visitor parking is free." in out


def test_docx():
    assert "cafeteria opens at 8:00" in convert_to_markdown("a.docx", make_docx("The cafeteria opens at 8:00"))


def test_xlsx_becomes_table():
    out = convert_to_markdown("a.xlsx", make_xlsx())
    assert "Asha" in out and "Bangalore" in out and "|" in out


def test_pptx():
    out = convert_to_markdown("a.pptx", make_pptx("Launch moves to March"))
    assert "Quarterly Plan" in out and "Launch moves to March" in out


def test_pdf():
    assert "Refunds take 14 days" in convert_to_markdown("a.pdf", make_pdf("Refunds take 14 days"))


@pytest.mark.parametrize("name", ["a.exe", "a.png", "a.zip", "noext"])
def test_unsupported_types_rejected(name):
    with pytest.raises(ConversionError, match="not supported"):
        convert_to_markdown(name, b"data")


def test_binary_and_empty_rejected():
    with pytest.raises(ConversionError, match="binary"):
        convert_to_markdown("a.txt", b"ab\x00cd")
    with pytest.raises(ConversionError, match="No text"):
        convert_to_markdown("a.txt", b"   \n ")


def test_corrupt_office_file_gives_friendly_error():
    with pytest.raises(ConversionError, match="corrupted"):
        convert_to_markdown("a.docx", b"this is not a zip file")


def test_pdf_without_text_explains_ocr():
    with pytest.raises(ConversionError):
        convert_to_markdown("a.pdf", make_pdf(""))


def test_stored_name():
    assert stored_name("notes.txt") == "notes.txt"
    assert stored_name("notes.md") == "notes.md"
    assert stored_name("report.pdf") == "report.pdf.md"
    assert stored_name("report.docx") == "report.docx.md"


def test_utf16_with_bom_is_text_not_binary():
    assert convert_to_markdown("a.txt", "hello bangalore".encode("utf-16")) == "hello bangalore"
