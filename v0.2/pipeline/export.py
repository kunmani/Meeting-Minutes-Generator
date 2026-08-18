import os
from datetime import datetime

from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Mm, Pt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from .minutes import parse_minutes_sections

DEFAULT_PPTX_TEMPLATE = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "양식_회의록 R01 (190704).pptx"))
_DEFAULT_TEMPLATE_LABELS = {"목적", "일시", "참석자", "회의내용"}

PPTX_FONT_NAME = "맑은 고딕"
PPTX_BODY_SIZE_PT = 10
PPTX_TITLE_SIZE_PT = 18

A4_LANDSCAPE_WIDTH = Mm(297)
A4_LANDSCAPE_HEIGHT = Mm(210)


def _find_table_shape(slide):
    for shape in slide.shapes:
        if shape.has_table:
            return shape.table
    return None


def _set_font(font, name=PPTX_FONT_NAME, size_pt=None):
    """python-pptx의 Font.name은 라틴 문자 typeface(a:latin)만 설정한다. 한글이
    실제로 지정한 폰트로 렌더링되려면 동아시아 문자 typeface(a:ea)도 함께 지정해야
    하는데(파워포인트는 스크립트별로 다른 폰트를 쓸 수 있게 되어 있음), python-pptx는
    이 속성에 대한 API를 제공하지 않아 XML을 직접 조작한다."""
    font.name = name
    if size_pt is not None:
        font.size = Pt(size_pt)

    rPr = font._rPr
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        latin = rPr.find(qn("a:latin"))
        if latin is not None:
            latin.addnext(ea)
        else:
            rPr.insert(0, ea)
    ea.set("typeface", name)


def _apply_text_frame_font(text_frame, size_pt, name=PPTX_FONT_NAME):
    for paragraph in text_frame.paragraphs:
        _set_font(paragraph.font, name=name, size_pt=size_pt)
        for run in paragraph.runs:
            _set_font(run.font, name=name, size_pt=size_pt)


def _set_cell_text(cell, text, size_pt=PPTX_BODY_SIZE_PT):
    cell.text = text
    _apply_text_frame_font(cell.text_frame, size_pt)


def _resize_slide_to_a4_landscape(prs):
    """기본 회의록 템플릿(양식_회의록 R01)이 A4가 아니라 예전 파워포인트 4:3
    크기(10x7.5인치)로 되어 있어서, 인쇄 시 용지 비율이 안 맞고 본문 내용이 길면
    슬라이드 경계를 벗어나 보이는 원인 중 하나였다. 슬라이드를 A4 가로(297x210mm)로
    바꾸고, 안에 있는 도형(표/제목/로고)들도 같은 비율로 다시 배치해서 레이아웃
    비율이 유지되게 한다."""
    old_width, old_height = prs.slide_width, prs.slide_height
    if old_width == A4_LANDSCAPE_WIDTH and old_height == A4_LANDSCAPE_HEIGHT:
        return
    width_scale = A4_LANDSCAPE_WIDTH / old_width
    height_scale = A4_LANDSCAPE_HEIGHT / old_height

    for slide in prs.slides:
        for shape in slide.shapes:
            shape.left = int(round(shape.left * width_scale))
            shape.top = int(round(shape.top * height_scale))
            shape.width = int(round(shape.width * width_scale))
            shape.height = int(round(shape.height * height_scale))

    prs.slide_width = A4_LANDSCAPE_WIDTH
    prs.slide_height = A4_LANDSCAPE_HEIGHT


def _is_default_minutes_template(prs):
    """업로드/기본 템플릿이 회사 표준 회의록 양식(R01)과 같은 구조인지 확인.
    (표 안에 목적/일시/참석자/회의내용 라벨이 그대로 있는지로 판별)
    """
    if len(prs.slides) == 0:
        return False
    table = _find_table_shape(prs.slides[0])
    if table is None:
        return False
    labels = {cell.text.strip() for row in table.rows for cell in row.cells}
    return _DEFAULT_TEMPLATE_LABELS.issubset(labels)


def _fill_default_minutes_template(prs, minutes_text, attendees, meeting_date):
    slide = prs.slides[0]
    table = _find_table_shape(slide)
    meeting_date = meeting_date or datetime.now().strftime("%Y-%m-%d")

    sections = dict(parse_minutes_sections(minutes_text))
    purpose = sections.get("회의 요약", "").strip() or "-"

    body_parts = []
    for title in ("안건별 정리", "결정사항", "액션아이템"):
        if sections.get(title, "").strip():
            body_parts.append(f"[{title}]\n{sections[title].strip()}")
    body = "\n\n".join(body_parts) if body_parts else minutes_text.strip() or "-"

    # 표 구조(양식_회의록 R01): [행,열] = 목적(0,0)/일시(1,0)/장소(1,2)/주관부서(1,4)/참석자(2,0)/회의내용(3,0)
    # 각 라벨 오른쪽(병합된) 셀에 실제 값을 채운다.
    _set_cell_text(table.cell(0, 1), purpose)
    _set_cell_text(table.cell(1, 1), meeting_date)
    _set_cell_text(table.cell(1, 3), "-")
    _set_cell_text(table.cell(1, 5), "-")
    _set_cell_text(table.cell(2, 1), ", ".join(attendees) if attendees else "-")
    _set_cell_text(table.cell(3, 1), body)

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        text = shape.text_frame.text.strip()
        if "제목" in text and "[회의록]" in text:
            shape.text_frame.text = f"[회의록] {meeting_date}"
            _apply_text_frame_font(shape.text_frame, PPTX_TITLE_SIZE_PT)
        elif "작성일" in text:
            shape.text_frame.text = f"▷작성일: {meeting_date}"
            _apply_text_frame_font(shape.text_frame, PPTX_BODY_SIZE_PT)


def _fill_default_minutes_template_from_fields(prs, fields):
    """미리보기/수정 탭의 구조화 입력폼 값(목적/일시/장소/참석자/회의내용)을 그대로 표에 채운다.
    minutes_text를 다시 파싱하지 않아서 화면에 보이는 것과 100% 동일하게 나온다."""
    slide = prs.slides[0]
    table = _find_table_shape(slide)
    date = (fields.get("date") or "").strip() or datetime.now().strftime("%Y-%m-%d")

    _set_cell_text(table.cell(0, 1), (fields.get("purpose") or "").strip() or "-")
    _set_cell_text(table.cell(1, 1), date)
    _set_cell_text(table.cell(1, 3), (fields.get("location") or "").strip() or "-")
    _set_cell_text(table.cell(1, 5), (fields.get("department") or "").strip() or "-")
    _set_cell_text(table.cell(2, 1), (fields.get("attendees") or "").strip() or "-")
    _set_cell_text(table.cell(3, 1), (fields.get("content") or "").strip() or "-")

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        text = shape.text_frame.text.strip()
        if "제목" in text and "[회의록]" in text:
            shape.text_frame.text = f"[회의록] {date}"
            _apply_text_frame_font(shape.text_frame, PPTX_TITLE_SIZE_PT)
        elif "작성일" in text:
            shape.text_frame.text = f"▷작성일: {date}"
            _apply_text_frame_font(shape.text_frame, PPTX_BODY_SIZE_PT)


def export_to_pptx(minutes_text, out_path, template_path=None, attendees=None, meeting_date=None, fields=None):
    """
    template_path가 주어지면 그 PPT 파일의 서식(디자인/레이아웃)을 그대로 사용하고,
    없으면(포맷 지정이 없으면) 회사 표준 회의록 양식(양식_회의록 R01)을 기본값으로 사용한다.
    그 양식(또는 같은 구조의 다른 템플릿)이면 표의 목적/일시/참석자/회의내용 칸에
    직접 채워 넣고, 구조가 다른 임의의 커스텀 템플릿이면 기존 방식대로 슬라이드를 새로 만든다.
    fields가 주어지면(미리보기/수정 탭의 구조화 입력폼 값) minutes_text 재파싱 없이 그대로 사용한다.
    """
    if not template_path and os.path.exists(DEFAULT_PPTX_TEMPLATE):
        template_path = DEFAULT_PPTX_TEMPLATE

    prs = Presentation(template_path) if template_path else Presentation()

    if template_path and _is_default_minutes_template(prs):
        _resize_slide_to_a4_landscape(prs)
        if fields:
            _fill_default_minutes_template_from_fields(prs, fields)
        else:
            _fill_default_minutes_template(prs, minutes_text, attendees or [], meeting_date)
        prs.save(out_path)
        return

    title_layout = prs.slide_layouts[0]
    title_slide = prs.slides.add_slide(title_layout)
    if title_slide.shapes.title:
        title_slide.shapes.title.text = "회의록"
    if len(title_slide.placeholders) > 1:
        title_slide.placeholders[1].text = meeting_date or datetime.now().strftime("%Y-%m-%d")

    body_layout_index = 1 if len(prs.slide_layouts) > 1 else 0
    body_layout = prs.slide_layouts[body_layout_index]

    for title, body in parse_minutes_sections(minutes_text):
        slide = prs.slides.add_slide(body_layout)
        if slide.shapes.title:
            slide.shapes.title.text = title

        body_placeholder = None
        for ph in slide.placeholders:
            if ph.placeholder_format.idx != 0:
                body_placeholder = ph
                break

        if body_placeholder is not None:
            lines = [l.strip("-• ").strip() for l in body.splitlines() if l.strip()] or ["(내용 없음)"]
            tf = body_placeholder.text_frame
            tf.text = lines[0]
            for line in lines[1:]:
                p = tf.add_paragraph()
                p.text = line

    prs.save(out_path)


_KOREAN_FONT_NAME = None


def _register_korean_font():
    global _KOREAN_FONT_NAME
    if _KOREAN_FONT_NAME:
        return _KOREAN_FONT_NAME

    candidates = [
        (r"C:\Windows\Fonts\malgun.ttf", "MalgunGothic"),
        (r"C:\Windows\Fonts\malgunbd.ttf", "MalgunGothicBold"),
    ]
    for path, name in candidates:
        if os.path.exists(path):
            pdfmetrics.registerFont(TTFont(name, path))
            _KOREAN_FONT_NAME = name
            return name

    _KOREAN_FONT_NAME = "Helvetica"  # 한글 폰트를 못 찾으면 최후 수단 (한글 미표시 위험)
    return _KOREAN_FONT_NAME


def _escape_for_pdf(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def export_to_pdf(minutes_text, out_path, fields=None):
    """fields가 주어지면(미리보기/수정 탭의 구조화 입력폼 값) 그 필드 순서(목적/일시/장소/
    주관부서-작성자/참석자/회의내용)대로 렌더링해서 화면 미리보기와 동일하게 만든다."""
    font_name = _register_korean_font()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("KTitle", parent=styles["Title"], fontName=font_name, fontSize=20)
    heading_style = ParagraphStyle(
        "KHeading", parent=styles["Heading2"], fontName=font_name, fontSize=14, spaceBefore=14, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "KBody", parent=styles["BodyText"], fontName=font_name, fontSize=10.5, leading=15
    )

    doc = SimpleDocTemplate(
        out_path, pagesize=A4, topMargin=20 * mm, bottomMargin=20 * mm, leftMargin=20 * mm, rightMargin=20 * mm
    )
    story = [Paragraph("회의록", title_style), Spacer(1, 8 * mm)]

    if fields:
        date = (fields.get("date") or "").strip() or datetime.now().strftime("%Y-%m-%d")
        sections = [
            ("목적", fields.get("purpose") or "-"),
            ("일시", date),
            ("장소", fields.get("location") or "-"),
            ("주관부서/작성자", fields.get("department") or "-"),
            ("참석자", fields.get("attendees") or "-"),
            ("회의내용", fields.get("content") or "-"),
        ]
    else:
        sections = parse_minutes_sections(minutes_text)

    for title, body in sections:
        story.append(Paragraph(_escape_for_pdf(title), heading_style))
        body_lines = [l.strip() for l in body.splitlines() if l.strip()] or ["(내용 없음)"]
        for line in body_lines:
            story.append(Paragraph(_escape_for_pdf(line), body_style))
        story.append(Spacer(1, 4 * mm))

    doc.build(story)
