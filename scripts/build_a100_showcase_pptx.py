"""Build minimalist, scientific, plain-Vietnamese A100 80 GB Showcase PPTX
directly from the official Cole template: D:\\Cole\\AIE\\Khung slide chuẩn - Template Slide.pptx.

Strict design & language compliance:
  - Inherits official Cole 10.0 x 5.625 in canvas, cover slide, blue header bar, green practice badge,
    bottom Cole logo & footer line, Arial typography, and official Cole closing slide.
  - Plain Vietnamese for beginners (minimal jargon/English, zero metaphors, zero rhetorical comparisons).
  - Explicitly details Qwen3.5 model specs/purpose, why larger models & VRAM are needed, tokens/s speed,
    explicit consumer GPU & RTX 5090 (32 GB) limits in comparison tables, and real A100 trial results.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = Path(r"D:\Cole\AIE\Khung slide chuẩn - Template Slide.pptx")
COLE_ASSETS_DIR = Path(r"C:\Users\giaba\.gemini\antigravity\brain\ffc3b526-cb99-4324-99bd-63a790da64b7\scratch\cole_brand_assets")
CHARTS_DIR = REPO_ROOT / "saved_showcase" / "ppt_assets_cole"
LIVE_SHOT_ANNOTATED = CHARTS_DIR / "live_trial_a100_annotated_vi.png"
OUT_PPTX = REPO_ROOT / "saved_showcase" / "Module_NLP_A100_80GB_Showcase.pptx"

# Official Cole light scientific palette
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_PANEL = RGBColor(0xF8, 0xFA, 0xFC)
C_PANEL_ALT = RGBColor(0xF1, 0xF5, 0xF9)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_TEXT = RGBColor(0x0F, 0x17, 0x2A)
C_BODY = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_COLE_BLUE = RGBColor(0x1D, 0x63, 0xDC)
C_SKY_BLUE = RGBColor(0x3B, 0x82, 0xF6)
C_COLE_GREEN = RGBColor(0x6A, 0xA8, 0x4F)
C_GREEN = RGBColor(0x15, 0x80, 0x3D)
C_AMBER = RGBColor(0xB4, 0x53, 0x09)
C_RED = RGBColor(0xB9, 0x1C, 0x1C)
C_PURPLE = RGBColor(0x6D, 0x28, 0xD9)

FONT_MAIN = "Arial"
DISCLAIMER_VI = "Nguyên mẫu nghiên cứu hỗ trợ tra cứu tài liệu y khoa — không phải thiết bị y tế được chứng nhận."


def _remove_slide_by_index(prs: Presentation, index: int) -> None:
    sld_id_lst = prs.slides._sldIdLst
    sld_id = sld_id_lst[index]
    r_id = sld_id.rId
    prs.part.drop_rel(r_id)
    sld_id_lst.remove(sld_id)


def _move_slide(prs: Presentation, old_index: int, new_index: int) -> None:
    sld_id_lst = prs.slides._sldIdLst
    el = sld_id_lst[old_index]
    sld_id_lst.remove(el)
    sld_id_lst.insert(new_index, el)


def _add_cole_content_slide_clean(prs: Presentation, source_bg_slide: object) -> object:
    """Add a new slide BEFORE deleting template slides (partname slide13.xml -> zero ZIP collisions)
    and clone Cole's official content-slide background (<p:bg> + image relationship)."""
    new_slide = prs.slides.add_slide(prs.slide_layouts[0])
    src_bg = source_bg_slide._element.cSld.bg
    if src_bg is not None:
        bg_copy = deepcopy(src_bg)
        blip = bg_copy.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
        if blip is not None:
            r_embed_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
            old_rid = blip.get(r_embed_attr)
            if old_rid and old_rid in source_bg_slide.part.rels:
                img_part = source_bg_slide.part.rels[old_rid].target_part
                new_rid = new_slide.part.relate_to(img_part, RT.IMAGE)
                blip.set(r_embed_attr, new_rid)
        new_slide._element.cSld.insert(0, bg_copy)
    return new_slide


def _disable_shape_shadow(shp: object) -> None:
    """Disable PowerPoint's theme default drop shadow (effectRef idx=2) for clean flat scientific boxes & masks."""
    shp.shadow.inherit = False
    style = shp._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}style")
    if style is not None:
        eff = style.find("{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef")
        if eff is not None:
            eff.set("idx", "0")


def _add_rect(
    slide: object,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill_color: RGBColor = C_PANEL,
    border_color: RGBColor | None = C_BORDER,
    border_pt: float = 0.9,
    rounded: bool = True,
) -> object:
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(st, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    _disable_shape_shadow(shp)
    return shp


def _add_text(
    slide: object,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    *,
    size: float = 11.0,
    bold: bool = False,
    color: RGBColor = C_BODY,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.18,
) -> object:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.name = FONT_MAIN
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def _clear_slide_shapes(slide: object) -> None:
    """Remove all existing placeholder shapes on a template slide while keeping its official <p:bg> intact."""
    sp_tree = slide.shapes._spTree
    for sh in list(slide.shapes):
        sp_tree.remove(sh._element)


def _prepare_cole_content_slide(
    slide: object,
    title: str,
    slide_num: int,
    total_slides: int,
    *,
    green_badge_text: str | None = None,
    title_size: float = 20.0,
) -> object:
    """Reuse an existing template slide IN-PLACE (zero add_slide ZIP collisions), preserving Cole's official
    slide background (blue header bar + white canvas + bottom blue footer line) and adding consistent Cole chrome."""
    _clear_slide_shapes(slide)

    if green_badge_text:
        # Official Cole Slide 8 green practice bar on left + main title on right
        _add_rect(slide, 0.0, 0.0, 2.85, 0.634, fill_color=C_COLE_GREEN, border_color=None, rounded=False)
        _add_text(slide, 0.22, 0.10, 2.48, 0.45, green_badge_text, size=18.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)
        _add_text(slide, 3.05, 0.10, 6.70, 0.45, title, size=17.5, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)
    else:
        _add_text(slide, 0.28, 0.10, 9.45, 0.46, title, size=title_size, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    # White mask over left end of template bottom blue line + official Cole blue logo (matching template Slide 5)
    _add_rect(slide, 0.0, 4.92, 2.65, 0.70, fill_color=C_WHITE, border_color=None, rounded=False)
    logo_path = COLE_ASSETS_DIR / "s5_sh2.png"
    if logo_path.exists():
        slide.shapes.add_picture(str(logo_path), Inches(0.10), Inches(4.96), width=Inches(1.24))

    # Concise research disclaimer & slide counter cleanly aligned directly below the template bottom blue line
    _add_text(slide, 2.75, 5.29, 6.25, 0.24, DISCLAIMER_VI, size=7.8, color=C_MUTED)
    _add_text(slide, 9.05, 5.27, 0.75, 0.25, f"{slide_num} / {total_slides}", size=8.5, bold=True, color=C_COLE_BLUE, align=PP_ALIGN.RIGHT)
    return slide


def _add_card(
    slide: object,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    accent: RGBColor,
    heading: str,
    body: str,
    heading_size: float = 11.5,
    body_size: float = 10.2,
) -> None:
    _add_rect(slide, left, top, width, height, fill_color=C_PANEL, border_color=C_BORDER)
    _add_rect(slide, left, top, 0.06, height, fill_color=accent, border_color=None, rounded=False)
    _add_text(slide, left + 0.15, top + 0.10, width - 0.24, 0.30, heading, size=heading_size, bold=True, color=C_TEXT)
    _add_text(slide, left + 0.15, top + 0.42, width - 0.24, height - 0.48, body, size=body_size, color=C_BODY, line_spacing=1.2)


def _add_kpi_box(
    slide: object,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    accent: RGBColor,
    label: str,
    value: str,
    detail: str,
) -> None:
    _add_rect(slide, left, top, width, height, fill_color=C_PANEL, border_color=C_BORDER)
    _add_rect(slide, left, top, 0.06, height, fill_color=accent, border_color=None, rounded=False)
    _add_text(slide, left + 0.14, top + 0.08, width - 0.22, 0.22, label, size=8.5, bold=True, color=C_MUTED)
    _add_text(slide, left + 0.14, top + 0.28, width - 0.22, 0.36, value, size=16.5, bold=True, color=accent)
    _add_text(slide, left + 0.14, top + 0.64, width - 0.22, height - 0.70, detail, size=9.4, color=C_BODY, line_spacing=1.18)


def _style_table(
    tbl: object,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    *,
    font_size: float = 9.3,
    header_size: float = 9.5,
    red_cols: tuple[int, ...] = (2, 3),
    green_col: int = 4,
) -> None:
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ci, h_txt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_COLE_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.07)
        cell.margin_right = Inches(0.07)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_MAIN
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, row_vals in enumerate(rows, start=1):
        bg_c = C_WHITE if ri % 2 == 1 else C_PANEL_ALT
        for ci, val in enumerate(row_vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.12
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = ci in (0, green_col)
            if ci == green_col:
                r.font.color.rgb = C_GREEN
            elif ci in red_cols and any(k in val for k in ("Tràn", "Không", "Vượt")):
                r.font.color.rgb = C_RED
            else:
                r.font.color.rgb = C_TEXT if ci == 0 else C_BODY


def build_presentation() -> Path:
    prs = Presentation(str(TEMPLATE_PATH))
    total_slides = 10

    # Add 1 extra Cole content slide BEFORE dropping template slides 1, 2, 4 -> allocates slide13.xml cleanly
    # with ZERO partname collisions, then place it right before template Slide 12 (Closing).
    _add_cole_content_slide_clean(prs, prs.slides[4])  # appended at index 12 (slide13.xml)
    _move_slide(prs, 12, 11)  # place right before Closing (now at index 12)
    for drop_idx in sorted([0, 1, 3], reverse=True):
        _remove_slide_by_index(prs, drop_idx)
    assert len(prs.slides) == total_slides, f"Expected {total_slides} slides, got {len(prs.slides)}"

    # =========================================================================
    # SLIDE 1 — GIOI THIEU TONG QUAN (Official Cole Blue Globe Cover)
    # =========================================================================
    s1 = prs.slides[0]
    # Update existing Title & Subtitle boxes cleanly while keeping Cole logo & blue globe background intact
    title_box = s1.shapes[3]
    title_box.left = Inches(0.65)
    title_box.top = Inches(1.30)
    title_box.width = Inches(8.70)
    title_box.height = Inches(1.40)
    tf_t = title_box.text_frame
    tf_t.clear()
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.alignment = PP_ALIGN.CENTER
    p_t.line_spacing = 1.15
    rt = p_t.add_run()
    rt.text = "LỢI THẾ CỦA GPU NVIDIA A100 80 GB\nTRONG HUẤN LUYỆN MÔ HÌNH NGÔN NGỮ"
    rt.font.name = FONT_MAIN
    rt.font.size = Pt(27)
    rt.font.bold = True
    rt.font.color.rgb = C_WHITE

    sub_box = s1.shapes[4]
    sub_box.left = Inches(0.75)
    sub_box.top = Inches(2.98)
    sub_box.width = Inches(8.50)
    sub_box.height = Inches(1.35)
    tf_s = sub_box.text_frame
    tf_s.clear()
    tf_s.word_wrap = True
    for i, line in enumerate(
        [
            "Giới thiệu tổng quan: Hỏi đáp và tra cứu tài liệu y khoa chống bịa thông tin",
            "Mô hình chính: Qwen3.5-9B (8,95 tỷ tham số)  |  Nhánh mở rộng: Qwen3.5-27B  |  GPU: A100 80 GB",
            "Nội dung: Thông số mô hình, giới hạn card phổ thông & RTX 5090, số liệu đo và kết quả dùng thử",
        ]
    ):
        ps = tf_s.paragraphs[0] if i == 0 else tf_s.add_paragraph()
        ps.alignment = PP_ALIGN.CENTER
        ps.line_spacing = 1.38
        rs = ps.add_run()
        rs.text = line
        rs.font.name = FONT_MAIN
        rs.font.size = Pt(12.2 if i < 2 else 11.0)
        rs.font.bold = i == 1
        rs.font.color.rgb = C_WHITE if i == 1 else RGBColor(0xF1, 0xF5, 0xF9)

    _add_text(s1, 0.65, 5.15, 8.70, 0.30, DISCLAIMER_VI, size=8.5, color=RGBColor(0xBF, 0xDB, 0xFE), align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 2 — THONG TIN MODEL QWEN3.5, VI SAO CAN MODEL LON, VRAM & TOKENS/S
    # =========================================================================
    s2 = _prepare_cole_content_slide(
        prs.slides[1],
        "Mô hình Qwen3.5 và yêu cầu tài nguyên tính toán",
        2,
        total_slides,
        title_size=20.0,
    )
    cards_s2 = [
        (
            C_COLE_BLUE,
            "1. Thông số và tác dụng của mô hình Qwen3.5",
            "• Mô hình chính: Qwen3.5-9B (8,95 tỷ tham số, 32 lớp, mã nguồn mở Apache-2.0); nhánh mở rộng: Qwen3.5-27B (27 tỷ tham số).\n"
            "• Tác dụng: đọc nhiều đoạn tóm tắt bài báo y khoa, trả lời đúng cấu trúc, trích dẫn nguyên văn và từ chối khi thiếu căn cứ.",
        ),
        (
            C_GREEN,
            "2. Vì sao cần bản 9B / 27B thay vì bản nhỏ (1B–4B)",
            "• Mô hình nhỏ ít tham số nên hạn chế khi suy luận câu hỏi y khoa nhiều bước, dễ bỏ sót thông tin mâu thuẫn và dễ sai định dạng.\n"
            "• Mô hình 8,95 tỷ tham số đạt 80% độ chính xác trên câu hỏi thi y khoa và đạt 95% đúng định dạng chuẩn sau huấn luyện.",
        ),
        (
            C_RED,
            "3. Tại sao cần nhiều bộ nhớ card đồ họa (VRAM)",
            "• VRAM là bộ nhớ riêng trên card đồ họa. Ở chuẩn 16-bit (2 byte/tham số), riêng nạp trọng số tĩnh của 9B cần ~18 GB, của 27B cần ~54 GB.\n"
            "• Khi huấn luyện phải chứa thêm đạo hàm, trạng thái cập nhật và dữ liệu trung gian theo độ dài văn bản (đo thực tế: 20,7 đến 43,4 GB).",
        ),
        (
            C_PURPLE,
            "4. Tốc độ xử lý và chỉ số tokens/s",
            "• tokens/s là số đơn vị từ mô hình xử lý được trong 1 giây. Tốc độ cao giúp rút ngắn thời gian mỗi vòng huấn luyện và kiểm thử.\n"
            "• Đo thực tế trên A100 80 GB: đạt 2.281 tokens/s (2.048 từ) và 2.237 tokens/s (4.096 từ), mỗi bước chỉ mất 0,90 đến 1,83 giây.",
        ),
    ]
    pos_s2 = [(0.32, 0.80), (5.10, 0.80), (0.32, 2.88), (5.10, 2.88)]
    for (lx, ty), (col, hd, bd) in zip(pos_s2, cards_s2):
        _add_card(s2, lx, ty, 4.58, 1.94, accent=col, heading=hd, body=bd, heading_size=11.1, body_size=9.8)

    # =========================================================================
    # SLIDE 3 — LOI THE 1: VRAM 80 GB VUOT GIOI HAN CARD PHO THONG & RTX 5090
    # =========================================================================
    s3 = _prepare_cole_content_slide(
        prs.slides[2],
        "Lợi thế 1: Dung lượng VRAM 80 GB vượt giới hạn RTX 5090",
        3,
        total_slides,
        title_size=19.5,
    )
    s3.shapes.add_picture(str(CHARTS_DIR / "chart_cole_1_vram_rtx5090.png"), Inches(0.24), Inches(0.76), width=Inches(6.48))

    _add_kpi_box(
        s3, 6.86, 0.84, 2.86, 1.24,
        accent=C_COLE_BLUE,
        label="VĂN BẢN 1.024 ĐƠN VỊ TỪ",
        value="20,7 – 20,8 GB",
        detail="Vượt giới hạn card phổ thông 8–16 GB ngay ở độ dài cơ bản.",
    )
    _add_kpi_box(
        s3, 6.86, 2.20, 2.86, 1.26,
        accent=C_RED,
        label="VĂN BẢN 2.048 ĐƠN VỊ TỪ",
        value="33,0 GB",
        detail="Vượt giới hạn 24 GB (RTX 4090) và vượt 32 GB của RTX 5090.",
    )
    _add_kpi_box(
        s3, 6.86, 3.58, 2.86, 1.26,
        accent=C_GREEN,
        label="VĂN BẢN 4.096 ĐƠN VỊ TỪ",
        value="43,4 GB",
        detail="Vượt cả RTX 5090 (32 GB) và A100 (40 GB); A100 80 GB dư 36,6 GB.",
    )

    # =========================================================================
    # SLIDE 4 — LOI THE 2: BANG DOI CHIEU CO MO HINH (CO COT CARD PHO THONG & RTX 5090)
    # =========================================================================
    s4 = _prepare_cole_content_slide(
        prs.slides[3],
        "Lợi thế 2: Giới hạn các cỡ mô hình trên GPU phổ thông và RTX 5090",
        4,
        total_slides,
        title_size=18.5,
    )
    headers_s4 = [
        "Mô hình và tác vụ",
        "Tham số & Trọng số tĩnh (16-bit)",
        "Card phổ thông (8–16 GB)\n& RTX 4090 (24 GB)",
        "RTX 5090 (32 GB)\n(Cao cấp cá nhân)",
        "NVIDIA A100 (80 GB)\n(Máy chủ)",
    ]
    rows_s4 = [
        [
            "Qwen3.5-4B\nHuấn luyện tinh chỉnh cơ bản",
            "4 tỷ (~8 GB)",
            "8 GB: thiếu VRAM;\n24 GB: chạy được",
            "Chạy được",
            "Chạy ổn định,\ncòn dư nhiều VRAM",
        ],
        [
            "Qwen3.5-9B\nTinh chỉnh (2.048 đơn vị từ)",
            "8,95 tỷ (~18 GB)\nĐo thật: 33,0 GB",
            "Tràn bộ nhớ\n(33,0 > 24 GB)",
            "Tràn bộ nhớ\n(33,0 > 32 GB)",
            "Chạy ổn định\n(còn dư 47,0 GB)",
        ],
        [
            "Qwen3.5-9B\nTinh chỉnh (4.096 đơn vị từ)",
            "8,95 tỷ (~18 GB)\nĐo thật: 43,4 GB",
            "Tràn bộ nhớ\n(43,4 > 24 GB)",
            "Tràn bộ nhớ\n(43,4 > 32 GB)",
            "Chạy ổn định\n(còn dư 36,6 GB)",
        ],
        [
            "Qwen3.5-9B\nCập nhật 100% tham số (8-bit)",
            "8,95 tỷ (~18 GB +\nđạo hàm + tối ưu)",
            "Không đáp ứng",
            "Vượt giới hạn 32 GB",
            "Khả thi sau bước\nkiểm tra VRAM thực tế",
        ],
        [
            "Qwen3.5-27B\nTinh chỉnh trực tiếp (16-bit)",
            "27 tỷ\n(~54 GB riêng trọng số)",
            "Không nạp được",
            "Không nạp được\n(54 > 32 GB)",
            "Nạp trực tiếp được\ntrên 1 thiết bị 80 GB",
        ],
    ]
    t4 = s4.shapes.add_table(len(rows_s4) + 1, 5, Inches(0.28), Inches(0.80), Inches(9.44), Inches(3.52)).table
    _style_table(t4, headers_s4, rows_s4, [2.24, 1.58, 1.92, 1.78, 1.92], font_size=8.8, header_size=9.0, red_cols=(2, 3), green_col=4)

    _add_rect(s4, 0.28, 4.44, 9.44, 0.42, fill_color=C_PANEL, border_color=C_BORDER)
    _add_text(
        s4, 0.40, 4.49, 9.20, 0.34,
        "Ghi chú: Dung lượng 54 GB của Qwen3.5-27B chỉ tính trọng số tĩnh ở chuẩn 16-bit (2 byte/tham số). Khi huấn luyện thực tế, tổng VRAM còn cộng thêm đạo hàm, trạng thái tối ưu và dữ liệu trung gian theo độ dài văn bản.",
        size=8.5,
        color=C_MUTED,
    )

    # =========================================================================
    # SLIDE 5 — LOI THE 3: TOC DO TOKENS/S & BANG DAC TINH PHAN CUNG (CO RTX 5090)
    # =========================================================================
    s5 = _prepare_cole_content_slide(
        prs.slides[4],
        "Lợi thế 3: Tốc độ tokens/s và thông số phần cứng",
        5,
        total_slides,
        title_size=19.5,
    )
    s5.shapes.add_picture(str(CHARTS_DIR / "chart_cole_2_speed_power.png"), Inches(0.25), Inches(0.78), width=Inches(4.55))

    headers_s5 = [
        "Thông số",
        "Card phổ thông\n(8–16 GB)",
        "RTX 5090\n(32 GB)",
        "NVIDIA A100\n(80 GB)",
    ]
    rows_s5 = [
        ["Dung lượng VRAM", "8 – 16 GB", "32 GB", "80 GB"],
        ["Loại bộ nhớ &\nbăng thông", "GDDR6\n256–512 GB/s", "GDDR7\n1.792 GB/s", "HBM2e (tự sửa lỗi)\n1.935 GB/s"],
        ["Mô hình nạp trực\ntiếp (16-bit)", "≤ 4 tỷ\ntham số", "≤ 9 tỷ\n(văn bản ngắn)", "27 tỷ tham số\ntrên 1 GPU"],
        ["Huấn luyện 9B\n(2.048–4.096 từ)", "Tràn bộ nhớ", "Tràn bộ nhớ\n(33–43 GB)", "2.237 – 2.281\ntokens/s"],
        ["Công suất thực đo\n& tốc độ ổ cứng", "Phụ thuộc\nmáy cá nhân", "Thiết kế\n575 W", "266 W thực đo\n1.589 MB/s"],
    ]
    t5 = s5.shapes.add_table(len(rows_s5) + 1, 4, Inches(4.92), Inches(0.84), Inches(4.80), Inches(3.82)).table
    _style_table(t5, headers_s5, rows_s5, [1.28, 1.05, 1.15, 1.32], font_size=8.6, header_size=8.8, red_cols=(1, 2), green_col=3)

    # =========================================================================
    # SLIDE 6 — KET QUA HUAN LUYEN THUC TE TREN A100 80 GB
    # =========================================================================
    s6 = _prepare_cole_content_slide(
        prs.slides[5],
        "Kết quả huấn luyện thực tế trên NVIDIA A100 80 GB",
        6,
        total_slides,
        title_size=19.5,
    )
    s6.shapes.add_picture(str(CHARTS_DIR / "chart_cole_3_training_loss.png"), Inches(0.24), Inches(0.82), width=Inches(6.28))

    _add_card(
        s6, 6.66, 0.84, 3.06, 1.24,
        accent=C_COLE_BLUE,
        heading="Giai đoạn 1 — Tinh chỉnh (10 bước)",
        body="• Sai số huấn luyện giảm: 2,138 → 1,078.\n• Độ chính xác từng từ: 60,8% → 75,4%.\n• Sai số kiểm định (221 ca): 1,202.",
        heading_size=10.5,
        body_size=9.4,
    )
    _add_card(
        s6, 6.66, 2.20, 3.06, 1.24,
        accent=C_GREEN,
        heading="Giai đoạn 2 — Chống bịa thông tin",
        body="• Tỷ lệ chọn câu có căn cứ tăng: 37,5% → 100%.\n• Sai số giảm còn 1,052 trong 19,2 giây.",
        heading_size=10.5,
        body_size=9.4,
    )
    _add_card(
        s6, 6.66, 3.56, 3.06, 1.24,
        accent=C_PURPLE,
        heading="Kiểm soát chất lượng kỹ thuật",
        body="• Sai số đồng bộ bản tham chiếu bước 0 = 0,0.\n• 50 cặp mẫu kiểm tra thủ công: 0% mẫu lỗi.",
        heading_size=10.5,
        body_size=9.4,
    )

    # =========================================================================
    # SLIDE 7 — KET QUA KIEM THU DOC LAP
    # =========================================================================
    s7 = _prepare_cole_content_slide(
        prs.slides[6],
        "Kết quả kiểm thử trên 20 câu hỏi y khoa độc lập",
        7,
        total_slides,
        title_size=19.5,
    )
    s7.shapes.add_picture(str(CHARTS_DIR / "chart_cole_4_eval_results.png"), Inches(0.24), Inches(0.82), width=Inches(6.22))

    _add_kpi_box(
        s7, 6.62, 0.84, 3.10, 1.24,
        accent=C_GREEN,
        label="ĐÚNG ĐỊNH DẠNG DỮ LIỆU CHUẨN",
        value="90,0% → 95,0%",
        detail="Số câu lỗi cấu trúc giảm từ 2/20 xuống 1/20 sau huấn luyện.",
    )
    _add_kpi_box(
        s7, 6.62, 2.20, 3.10, 1.24,
        accent=C_COLE_BLUE,
        label="ĐỘ CHÍNH XÁC CHUYÊN MÔN",
        value="80,0%",
        detail="Đúng 16/20 câu thi y khoa độc lập (khoảng tin cậy 95%: 60%–95%).",
    )
    _add_kpi_box(
        s7, 6.62, 3.56, 3.10, 1.24,
        accent=C_PURPLE,
        label="CHỐNG RÒ RỈ & ĐỘ ỔN ĐỊNH",
        value="7/7 đạt | 88,0%",
        detail="Đã loại 618 mẫu trùng; độ ổn định ước lượng mức tin cậy đạt 88,0%.",
    )

    # =========================================================================
    # SLIDE 8 — KET QUA DUNG THU (1/2): ANH CHUP THAT CO KHOANH VUNG [1]-[4]
    # =========================================================================
    s8 = _prepare_cole_content_slide(
        prs.slides[7],
        "Ảnh chụp giao diện thật trên A100 80 GB (1/2)",
        8,
        total_slides,
        green_badge_text="Kết quả dùng thử",
    )
    _add_text(
        s8, 0.28, 0.70, 9.44, 0.28,
        "Câu hỏi đưa vào hệ thống (PMID_14992556): Có thể đơn giản hóa cách phân tích dữ liệu đo pH thực quản 24 giờ không?",
        size=9.6,
        bold=True,
        color=C_TEXT,
    )
    # Left: Large real A100 screenshot with crisp numbered boxes [1]-[4]
    _add_rect(s8, 0.24, 1.02, 6.08, 3.46, fill_color=C_PANEL, border_color=C_BORDER)
    s8.shapes.add_picture(str(LIVE_SHOT_ANNOTATED), Inches(0.30), Inches(1.08), width=Inches(5.96))
    _add_text(
        s8, 0.24, 4.52, 6.08, 0.34,
        "*42,5 giây đã bao gồm thời gian nạp trọng số mô hình lần đầu lên bộ nhớ GPU A100 80 GB.",
        size=8.2,
        color=C_MUTED,
    )

    # Right: 4 color-matched [1]-[4] explanation cards mapping 1-to-1 to the numbered boxes on screen
    callouts_s8 = [
        (
            C_RED,
            "[1] Báo lỗi trích dẫn & mã thô (Bản gốc)",
            "Bộ kiểm tra báo chưa xác minh được nguồn (UNVERIFIED) và chuyển sang hiện mã thô (RAW_OUTPUT).",
        ),
        (
            C_AMBER,
            "[2] In mã kỹ thuật bị cắt cụt (Bản gốc)",
            "Viết dài quá giới hạn và dừng đột ngột ở cuối (\"confidence\": 0.85), phần mềm không tách được câu trả lời.",
        ),
        (
            C_PURPLE,
            "[3] Nhãn an toàn & văn bản sạch (Đã huấn luyện)",
            "Bật nhãn từ chối do bằng chứng trái chiều và hiển thị câu trả lời rõ ràng, không lộ mã kỹ thuật.",
        ),
        (
            C_GREEN,
            "[4] 2 khung trích dẫn nguyên văn (Đã huấn luyện)",
            "Tách riêng 2 câu trích nguyên văn từ đúng bài báo PMID_14992556 để người đọc kiểm tra trực tiếp.",
        ),
    ]
    for idx_c, (acc_c, hd_c, bd_c) in enumerate(callouts_s8):
        cy = 1.02 + idx_c * 0.96
        _add_rect(s8, 6.46, cy, 3.28, 0.88, fill_color=C_PANEL, border_color=C_BORDER)
        _add_rect(s8, 6.46, cy, 0.06, 0.88, fill_color=acc_c, border_color=None, rounded=False)
        _add_text(s8, 6.58, cy + 0.05, 3.10, 0.24, hd_c, size=8.8, bold=True, color=acc_c)
        _add_text(s8, 6.58, cy + 0.29, 3.10, 0.56, bd_c, size=8.4, color=C_BODY, line_spacing=1.15)

    # =========================================================================
    # SLIDE 9 — KET QUA DUNG THU (2/2): NOI DUNG HOI DAP DICH SANG TIENG VIET
    # =========================================================================
    s9_trial = _prepare_cole_content_slide(
        prs.slides[8],
        "Nội dung hỏi đáp dịch sang tiếng Việt (2/2)",
        9,
        total_slides,
        green_badge_text="Kết quả dùng thử",
    )
    # Top Question Banner (clear Vietnamese medical question)
    _add_rect(s9_trial, 0.28, 0.74, 9.44, 0.62, fill_color=RGBColor(0xEF, 0xF6, 0xFF), border_color=C_SKY_BLUE, border_pt=1.0)
    _add_text(
        s9_trial, 0.40, 0.78, 9.20, 0.54,
        "Câu hỏi thử nghiệm (nguồn bài báo y khoa PMID_14992556):\n"
        "\"Có thể đơn giản hóa cách phân tích dữ liệu đo pH thực quản 24 giờ (bằng cách bỏ giai đoạn bữa ăn và 2 giờ sau ăn) không?\"",
        size=9.5,
        bold=True,
        color=C_TEXT,
        line_spacing=1.22,
    )

    # Left Card: Baseline (A0) translated behavior in plain Vietnamese
    _add_rect(s9_trial, 0.28, 1.48, 4.58, 3.22, fill_color=C_PANEL, border_color=C_BORDER)
    _add_rect(s9_trial, 0.28, 1.48, 4.58, 0.36, fill_color=C_AMBER, border_color=None, rounded=False)
    _add_text(
        s9_trial, 0.40, 1.52, 4.34, 0.28,
        "MÔ HÌNH GỐC (chưa huấn luyện) — 23,3 giây",
        size=10.2,
        bold=True,
        color=C_WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_text(
        s9_trial, 0.40, 1.94, 4.34, 2.68,
        "• Kết quả hiển thị thực tế:\n"
        "  Toàn bộ khung màn hình in thô đoạn mã kỹ thuật bằng tiếng Anh dạng {\"eval_track\": ... \"confidence\": 0.85 (ngắt ngang).\n\n"
        "• Lỗi gặp phải:\n"
        "  Viết quá dài dẫn tới chạm ngưỡng giới hạn, bị cắt cụt ở cuối (thiếu dấu đóng kết thúc) nên phần mềm không thể tách nội dung trả lời.\n\n"
        "• Kiểm tra độ tin cậy nguồn:\n"
        "  Hệ thống đánh dấu ĐỎ: chưa xác minh được câu trích dẫn nào.",
        size=9.5,
        color=C_BODY,
        line_spacing=1.22,
    )

    # Right Card: Trained SFT+DPO translated answer & verbatim quotes in plain Vietnamese
    _add_rect(s9_trial, 5.06, 1.48, 4.66, 3.22, fill_color=C_PANEL, border_color=C_BORDER)
    _add_rect(s9_trial, 5.06, 1.48, 4.66, 0.36, fill_color=C_GREEN, border_color=None, rounded=False)
    _add_text(
        s9_trial, 5.18, 1.52, 4.42, 0.28,
        "SAU HUẤN LUYỆN TRÊN A100 80 GB — 42,5 giây*",
        size=10.2,
        bold=True,
        color=C_WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_text(
        s9_trial, 5.18, 1.90, 4.42, 1.54,
        "• Kết quả hiển thị: Văn bản trả lời sạch, bật nhãn an toàn màu tím, không lộ mã kỹ thuật.\n"
        "• Quyết định: TỪ CHỐI kết luận đơn giản (Có / Không) vì bài báo có 2 kết quả trái chiều:\n"
        "  - Chỉ bỏ bữa ăn: khớp tốt với cách đọc thủ công (phát hiện 79% ca bệnh).\n"
        "  - Bỏ thêm 2 giờ sau ăn: gây 21%–50% âm tính giả (nguy cơ bỏ sót bệnh).",
        size=9.0,
        color=C_BODY,
        line_spacing=1.18,
    )
    # Two highlighted Vietnamese translated quote boxes inside the right card
    _add_rect(s9_trial, 5.18, 3.46, 4.42, 0.54, fill_color=C_WHITE, border_color=C_GREEN, border_pt=0.8)
    _add_text(
        s9_trial, 5.26, 3.49, 4.26, 0.48,
        "Trích dẫn 1 [PMID_14992556] (đã đối chiếu nguyên văn):\n\"Dữ liệu khi bỏ bữa ăn khớp tốt nhất với dữ liệu đã hiệu chỉnh thủ công.\"",
        size=8.3,
        color=C_TEXT,
        line_spacing=1.15,
    )
    _add_rect(s9_trial, 5.18, 4.06, 4.42, 0.55, fill_color=C_WHITE, border_color=C_GREEN, border_pt=0.8)
    _add_text(
        s9_trial, 5.26, 4.09, 4.26, 0.49,
        "Trích dẫn 2 [PMID_14992556] (đã đối chiếu nguyên văn):\n\"Tuy nhiên, bỏ bữa ăn kèm 2 giờ sau ăn gây 21%–50% kết quả âm tính giả.\"",
        size=8.3,
        color=C_TEXT,
        line_spacing=1.15,
    )
    _add_text(
        s9_trial, 5.06, 4.74, 4.66, 0.22,
        "*42,5 giây đã bao gồm thời gian nạp trọng số mô hình lần đầu lên bộ nhớ GPU.",
        size=7.9,
        color=C_MUTED,
    )

    # =========================================================================
    # SLIDE 10 — OFFICIAL COLE CLOSING SLIDE (Template Slide 12 in-place!)
    # =========================================================================
    s10 = prs.slides[9]
    close_tb = s10.shapes[2]
    close_tb.left = Inches(0.75)
    close_tb.top = Inches(0.75)
    close_tb.width = Inches(5.55)
    close_tb.height = Inches(1.55)
    tf_c = close_tb.text_frame
    tf_c.clear()
    tf_c.word_wrap = True
    p0 = tf_c.paragraphs[0]
    p0.line_spacing = 1.15
    r0 = p0.add_run()
    r0.text = "Cảm ơn\nđã theo dõi!"
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(34)
    r0.font.bold = True
    r0.font.color.rgb = C_COLE_BLUE

    _add_card(
        s10,
        0.75,
        2.48,
        5.55,
        2.12,
        accent=C_COLE_BLUE,
        heading="Tóm tắt số liệu đo thực tế trên NVIDIA A100 80 GB",
        body="• Bộ nhớ VRAM: 33,0 GB (2.048 từ) và 43,4 GB (4.096 từ) — vượt giới hạn 32 GB của RTX 5090.\n"
             "• Cỡ mô hình: nạp trực tiếp 27 tỷ tham số (16-bit, ~54 GB) trên 1 GPU.\n"
             "• Tốc độ & công suất: 2.237 – 2.281 tokens/s; 266 W thực đo.\n"
             "• Kiểm thử & dùng thử: 80% chính xác, 95% đúng định dạng, trích dẫn nguyên văn và tự từ chối khi tài liệu mâu thuẫn.",
        heading_size=10.8,
        body_size=9.5,
    )
    _add_text(s10, 0.75, 5.10, 5.55, 0.30, DISCLAIMER_VI, size=8.0, color=C_MUTED)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved Cole-Template PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slides)")
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
