from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = PROJECT_ROOT / "LAPORAN_RESTORASI_SEGMENTASI_FINAL.docx"


def set_cell_margins(cell, top=80, start=100, bottom=80, end=100):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)

    for margin_name, margin_value in (
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ):
        node = tc_mar.find(qn(f"w:{margin_name}"))
        if node is None:
            node = OxmlElement(f"w:{margin_name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(margin_value))
        node.set(qn("w:type"), "dxa")


def format_document(document):
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True

    for style_name in ("Heading 1", "Heading 2", "Heading 3"):
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.widow_control = True

    document.styles["Heading 1"].font.size = Pt(14)
    document.styles["Heading 1"].font.bold = True
    document.styles["Heading 1"].paragraph_format.space_before = Pt(10)
    document.styles["Heading 1"].paragraph_format.space_after = Pt(8)

    document.styles["Heading 2"].font.size = Pt(12)
    document.styles["Heading 2"].font.bold = True
    document.styles["Heading 2"].paragraph_format.space_before = Pt(8)
    document.styles["Heading 2"].paragraph_format.space_after = Pt(5)

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        style_name = paragraph.style.name if paragraph.style else ""

        if not text:
            continue

        is_heading = style_name.startswith("Heading")
        is_cover_or_caption = (
            "Gambar " in text
            or "NAMA KELOMPOK" in text
            or "UNIVERSITAS NUSA PUTRA" in text
            or "PROGRAM STUDI" in text
        )

        if is_heading:
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER
                if text in {
                    "BAB I",
                    "BAB II",
                    "BAB III",
                    "BAB IV",
                    "BAB V",
                    "KATA PENGANTAR",
                    "DAFTAR ISI",
                    "DAFTAR PUSTAKA",
                    "LAMPIRAN",
                    "PENDAHULUAN",
                    "TINJAUAN PUSTAKA",
                    "METODOLOGI PENELITIAN",
                    "HASIL DAN PEMBAHASAN",
                    "PENUTUP",
                }
                else WD_ALIGN_PARAGRAPH.LEFT
            )
        elif is_cover_or_caption:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if not text.startswith(("•", "-", "1.", "2.", "3.", "4.", "5.", "6.", "7.")):
                paragraph.paragraph_format.first_line_indent = paragraph.paragraph_format.first_line_indent or Pt(24)

        paragraph.paragraph_format.widow_control = True

    for table in document.tables:
        table.alignment = 1
        for row_index, row in enumerate(table.rows):
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                set_cell_margins(cell)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.line_spacing = 1.08
                    paragraph.paragraph_format.space_before = Pt(0)
                    paragraph.paragraph_format.space_after = Pt(0)
                    paragraph.paragraph_format.widow_control = True
                    paragraph.alignment = (
                        WD_ALIGN_PARAGRAPH.CENTER
                        if row_index == 0
                        else WD_ALIGN_PARAGRAPH.LEFT
                    )
                    for run in paragraph.runs:
                        run.font.name = "Times New Roman"
                        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
                        run.font.size = Pt(10)

        for cell in table.rows[0].cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.bold = True

    for section in document.sections:
        section.top_margin = section.top_margin
        section.bottom_margin = section.bottom_margin
        section.left_margin = section.left_margin
        section.right_margin = section.right_margin
        for paragraph in section.footer.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            for run in paragraph.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(10)


def main():
    document = Document(DOCX_PATH)
    format_document(document)

    document.core_properties.title = (
        "Laporan Pipeline Deep Learning Restorasi Citra dan Segmentasi Semantik"
    )
    document.core_properties.subject = "Pengolahan Citra Digital"
    document.core_properties.author = "Kelompok"
    document.core_properties.comments = (
        "Laporan final berdasarkan hasil evaluasi aktual pada dataset CamVid."
    )
    document.save(DOCX_PATH)
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
