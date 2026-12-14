"""Build minimalist, scientific, plain-Vietnamese A100 80 GB Showcase PPTX (16:9).

Focuses strictly on:
  - Quantitative advantages of NVIDIA A100 80 GB (memory capacity, parameter scale, context length, speed)
  - Real training, evaluation, and live interactive trial results from GPU 49
  - Plain Vietnamese suitable for beginners (minimal jargon/English, zero metaphors, zero rhetorical comparisons)
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "saved_showcase" / "ppt_assets_vi"
OUT_PPTX = REPO_ROOT / "saved_showcase" / "Module_NLP_A100_80GB_Showcase.pptx"

# Minimalist dark scientific palette matching Module CV aesthetic
C_BG = RGBColor(0x0D, 0x11, 0x17)
C_PANEL = RGBColor(0x16, 0x1B, 0x22)
C_PANEL_ALT = RGBColor(0x11, 0x18, 0x24)
C_BORDER = RGBColor(0x30, 0x36, 0x3D)
C_TEXT = RGBColor(0xF0, 0xF6, 0xFC)
C_BODY = RGBColor(0xC9, 0xD1, 0xD9)
C_MUTED = RGBColor(0x8B, 0x94, 0x9E)
C_BLUE = RGBColor(0x2F, 0x81, 0xF7)
C_LBLUE = RGBColor(0x58, 0xA6, 0xFF)
C_GREEN = RGBColor(0x3F, 0xB9, 0x50)
C_AMBER = RGBColor(0xD2, 0x99, 0x22)
C_PURPLE = RGBColor(0xA3, 0x71, 0xF7)
C_RED = RGBColor(0xF8, 0x51, 0x49)

FONT_MAIN = "Segoe UI"
DISCLAIMER_VI = "Nguyên mẫu nghiên cứu hỗ trợ tra cứu tài liệu y khoa — không phải thiết bị y tế được chứng nhận."


def _new_slide(prs: Presentation) -> object:
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = C_BG
    return slide


def _add_rect(
    slide: object,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill_color: RGBColor = C_PANEL,
    border_color: RGBColor | None = C_BORDER,
    border_pt: float = 1.0,
    rounded: bool = True,
) -> object:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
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
    return shp


def _add_text(
    slide: object,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    *,
    size: float = 14,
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
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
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


def _add_header_and_footer(slide: object, slide_num: int, total: int, kicker: str, title: str, subtitle: str | None = None) -> None:
    # Subtle top accent bar
    _add_rect(slide, 0.0, 0.0, 13.333, 0.06, fill_color=C_BLUE, border_color=None, rounded=False)
    _add_text(slide, 0.65, 0.28, 10.5, 0.28, kicker.upper(), size=10.5, bold=True, color=C_LBLUE)
    _add_text(slide, 0.65, 0.54, 12.0, 0.52, title, size=24, bold=True, color=C_TEXT)
    if subtitle:
        _add_text(slide, 0.65, 1.06, 12.0, 0.34, subtitle, size=12.5, color=C_MUTED)
    # Thin horizontal divider
    div_y = 1.44 if subtitle else 1.15
    _add_rect(slide, 0.65, div_y, 12.03, 0.015, fill_color=C_BORDER, border_color=None, rounded=False)
    # Minimal footer
    _add_text(slide, 0.65, 7.08, 10.5, 0.28, DISCLAIMER_VI, size=9.5, color=C_MUTED)
    _add_text(slide, 11.4, 7.08, 1.28, 0.28, f"{slide_num} / {total}", size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT)


def _add_metric_card(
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
    _add_rect(slide, left, top, 0.07, height, fill_color=accent, border_color=None, rounded=False)
    _add_text(slide, left + 0.20, top + 0.14, width - 0.30, 0.28, label, size=10.5, bold=True, color=C_MUTED)
    _add_text(slide, left + 0.20, top + 0.42, width - 0.30, 0.46, value, size=22, bold=True, color=accent)
    _add_text(slide, left + 0.20, top + 0.90, width - 0.30, height - 1.00, detail, size=11.5, color=C_BODY, line_spacing=1.2)


def _add_info_card(
    slide: object,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    accent: RGBColor,
    heading: str,
    body: str,
    heading_size: float = 13.0,
    body_size: float = 12.0,
) -> None:
    _add_rect(slide, left, top, width, height, fill_color=C_PANEL, border_color=C_BORDER)
    _add_rect(slide, left, top, width, 0.05, fill_color=accent, border_color=None, rounded=False)
    _add_text(slide, left + 0.18, top + 0.15, width - 0.36, 0.34, heading, size=heading_size, bold=True, color=C_TEXT)
    _add_text(slide, left + 0.18, top + 0.54, width - 0.36, height - 0.66, body, size=body_size, color=C_BODY, line_spacing=1.22)


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    total_slides = 8

    # =========================================================================
    # SLIDE 1 — COVER
    # =========================================================================
    s1 = _new_slide(prs)
    _add_rect(s1, 0.0, 0.0, 13.333, 0.08, fill_color=C_BLUE, border_color=None, rounded=False)
    _add_text(s1, 0.75, 0.85, 11.8, 0.34, "BÁO CÁO KẾT QUẢ THỰC NGHIỆM PHẦN CỨNG XỬ LÝ NGÔN NGỮ", size=12, bold=True, color=C_LBLUE)
    _add_text(
        s1,
        0.75,
        1.28,
        11.8,
        1.35,
        "Lợi thế của GPU NVIDIA A100 80 GB\ntrong huấn luyện mô hình ngôn ngữ lớn",
        size=36,
        bold=True,
        color=C_TEXT,
        line_spacing=1.15,
    )
    _add_text(
        s1,
        0.75,
        2.82,
        11.4,
        0.78,
        "Bài toán thực nghiệm: Hỏi đáp và tra cứu tài liệu y khoa chống bịa thông tin\nThiết bị đo thực tế: NVIDIA A100 80 GB  |  Mô hình lõi: Qwen3.5-9B (8,95 tỷ tham số)",
        size=15,
        color=C_BODY,
        line_spacing=1.35,
    )
    _add_rect(s1, 0.75, 3.82, 11.83, 0.02, fill_color=C_BORDER, border_color=None, rounded=False)

    kpis = [
        (C_LBLUE, "BỘ NHỚ CARD ĐỒ HỌA", "80 GB", "Còn dư 36,6 GB ngay cả khi chạy văn bản dài 4.096 đơn vị từ."),
        (C_GREEN, "TỐC ĐỘ HUẤN LUYỆN", "2.281 / giây", "Số đơn vị từ xử lý mỗi giây đo trong 20 bước thực tế."),
        (C_PURPLE, "QUY MÔ THAM SỐ", "8,95 tỷ", "Đáp ứng trực tiếp từ 9 tỷ đến 27 tỷ tham số trên 1 thiết bị."),
        (C_AMBER, "KẾT QUẢ KIỂM THỬ", "80% | 95%", "80% độ chính xác y khoa; 95% đúng định dạng dữ liệu chuẩn."),
    ]
    cw = 2.78
    gap = 0.24
    for i, (col, lbl, val, det) in enumerate(kpis):
        _add_metric_card(s1, 0.75 + i * (cw + gap), 4.18, cw, 1.95, accent=col, label=lbl, value=val, detail=det)

    _add_text(s1, 0.75, 6.85, 11.8, 0.35, DISCLAIMER_VI, size=10.5, color=C_MUTED)

    # =========================================================================
    # SLIDE 2 — 4 YEU TO PHAN CUNG QUYET DINH
    # =========================================================================
    s2 = _new_slide(prs)
    _add_header_and_footer(
        s2,
        2,
        total_slides,
        "Tổng quan bài toán",
        "Bốn yếu tố phần cứng quyết định khi huấn luyện mô hình ngôn ngữ",
        "Tất cả thông số dưới đây giải thích trực tiếp yêu cầu tài nguyên của hệ thống hỏi đáp tài liệu y khoa.",
    )
    cards_s2 = [
        (
            C_BLUE,
            "1. Số lượng tham số của mô hình",
            "Mô hình ngôn ngữ lưu kiến thức trong hàng tỷ con số gọi là tham số.\n\n"
            "• Mô hình Qwen3.5-9B có 8,95 tỷ tham số.\n"
            "• Mô hình cỡ lớn trong dự án có 27 tỷ tham số.\n"
            "Số tham số tăng làm tăng tuyến tính dung lượng bộ nhớ cần nạp.",
        ),
        (
            C_GREEN,
            "2. Dung lượng bộ nhớ card đồ họa (GB)",
            "Khi huấn luyện, card đồ họa phải giữ đồng thời 3 phần dữ liệu:\n\n"
            "• Trọng số của mô hình.\n"
            "• Giá trị đạo hàm và trạng thái cập nhật.\n"
            "• Dữ liệu tính toán trung gian của văn bản đầu vào.\n"
            "Nếu tổng dung lượng vượt giới hạn vật lý, chương trình dừng lỗi.",
        ),
        (
            C_PURPLE,
            "3. Độ dài văn bản đọc trong một lần",
            "Bài toán tra cứu y khoa cần nạp cùng lúc câu hỏi và nhiều đoạn tóm tắt bài báo khoa học.\n\n"
            "• Mức cơ bản: 1.024 đơn vị từ.\n"
            "• Mức mở rộng: 2.048 đến 4.096 đơn vị từ.\n"
            "Độ dài văn bản tăng làm bộ nhớ trung gian tăng nhanh.",
        ),
        (
            C_AMBER,
            "4. Tốc độ xử lý và tính toán 16-bit",
            "NVIDIA A100 80 GB hỗ trợ trực tiếp định dạng số 16-bit.\n\n"
            "• Mỗi tham số chiếm 2 byte thay vì 4 byte.\n"
            "• Xử lý song song hàng nghìn phép tính ma trận.\n"
            "• Duy trì tốc độ đo thực tế trên 2.200 đơn vị từ mỗi giây.",
        ),
    ]
    w2, h2 = 5.82, 2.42
    positions_s2 = [(0.65, 1.72), (6.85, 1.72), (0.65, 4.38), (6.85, 4.38)]
    for (lx, ty), (col, hd, bd) in zip(positions_s2, cards_s2):
        _add_info_card(s2, lx, ty, w2, h2, accent=col, heading=hd, body=bd)

    # =========================================================================
    # SLIDE 3 — LOI THE 1: BO NHO 80 GB DO THUC TE
    # =========================================================================
    s3 = _new_slide(prs)
    _add_header_and_footer(
        s3,
        3,
        total_slides,
        "Lợi thế 1 — Dung lượng bộ nhớ",
        "Bộ nhớ 80 GB đáp ứng mô hình 9 tỷ tham số và văn bản dài",
        "Số liệu đo trực tiếp trên NVIDIA A100 80 GB với mô hình Qwen3.5-9B (8,95 tỷ tham số) ở định dạng số 16-bit.",
    )
    s3.shapes.add_picture(str(ASSETS_DIR / "chart_vi_1_vram.png"), Inches(0.55), Inches(1.60), width=Inches(8.45))

    _add_metric_card(
        s3, 9.20, 1.66, 3.48, 1.62,
        accent=C_LBLUE,
        label="VĂN BẢN 1.024 ĐƠN VỊ TỪ",
        value="20,7 – 20,8 GB",
        detail="Mức cấp phát khi huấn luyện tinh chỉnh và chống bịa thông tin. Vượt giới hạn 8 GB.",
    )
    _add_metric_card(
        s3, 9.20, 3.44, 3.48, 1.56,
        accent=C_AMBER,
        label="VĂN BẢN 2.048 ĐƠN VỊ TỪ",
        value="33,0 GB",
        detail="Mức cấp phát đo thực tế trong 20 bước. Vượt giới hạn vật lý 24 GB.",
    )
    _add_metric_card(
        s3, 9.20, 5.16, 3.48, 1.62,
        accent=C_GREEN,
        label="VĂN BẢN 4.096 ĐƠN VỊ TỪ",
        value="43,4 GB",
        detail="Vượt giới hạn vật lý 40 GB. Trên A100 80 GB vẫn còn dư 36,6 GB bộ nhớ trống.",
    )

    # =========================================================================
    # SLIDE 4 — LOI THE 2: QUY MO MO HINH CHAY TRUC TIEP
    # =========================================================================
    s4 = _new_slide(prs)
    _add_header_and_footer(
        s4,
        4,
        total_slides,
        "Lợi thế 2 — Quy mô mô hình",
        "Đáp ứng cỡ mô hình 4 tỷ đến 27 tỷ tham số trên một thiết bị",
        "Dung lượng trọng số tĩnh tính theo định dạng 16-bit (2 byte/tham số), kết hợp số đo huấn luyện thực tế.",
    )
    headers = [
        "Mô hình và tác vụ huấn luyện",
        "Số tham số",
        "Bộ nhớ trọng số tĩnh\n(16-bit)",
        "Giới hạn 24 GB / 40 GB",
        "NVIDIA A100 80 GB",
    ]
    rows_s4 = [
        ["Qwen3.5-4B\nHuấn luyện tinh chỉnh cơ bản", "4 tỷ", "~8 GB", "Đáp ứng trên cả 24 GB và 40 GB", "Đáp ứng, còn dư bộ nhớ"],
        ["Qwen3.5-9B\nHuấn luyện tinh chỉnh (2.048 – 4.096 từ)", "8,95 tỷ", "~18 GB\n(đo thật: 33,0–43,4 GB)", "Không đủ ở 24 GB;\nvượt 40 GB tại 4.096 từ", "Đáp ứng ổn định,\nkhông tràn bộ nhớ"],
        ["Qwen3.5-9B\nHuấn luyện chống bịa thông tin", "8,95 tỷ\n+ bản tham chiếu", "~18 GB\n+ dữ liệu tham chiếu", "Chật bộ nhớ ở 24 GB;\nchạy được ở 40 GB", "Đáp ứng ổn định\n(đo thật: 20,8 GB)"],
        ["Qwen3.5-9B\nCập nhật toàn bộ tham số (bộ tối ưu 8-bit)", "8,95 tỷ\n(cập nhật 100%)", "~18 GB + đạo hàm\n+ trạng thái tối ưu", "Không đủ bộ nhớ\ntrên cả 24 GB và 40 GB", "Khả thi sau bước\nkiểm tra bộ nhớ thực tế"],
        ["Qwen3.5-27B\nHuấn luyện tinh chỉnh trực tiếp", "27 tỷ", "~54 GB\n(chỉ riêng trọng số)", "Không nạp được\n(54 GB lớn hơn 40 GB)", "Nạp trực tiếp được\ntrên 1 thiết bị 80 GB"],
    ]
    tbl_shape = s4.shapes.add_table(len(rows_s4) + 1, 5, Inches(0.65), Inches(1.66), Inches(12.03), Inches(4.45))
    tbl = tbl_shape.table
    col_widths = [3.35, 1.50, 2.15, 2.53, 2.50]
    for ci, cw_in in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw_in)

    for ci, h_txt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x1F, 0x29, 0x37)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_MAIN
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = C_TEXT

    for ri, row_vals in enumerate(rows_s4, start=1):
        bg_c = C_PANEL if ri % 2 == 1 else C_PANEL_ALT
        for ci, val in enumerate(row_vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.15
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(11.5)
            r.font.bold = ci in (0, 4)
            if ci == 4:
                r.font.color.rgb = C_GREEN
            elif ci == 3 and ("Không" in val):
                r.font.color.rgb = C_RED
            else:
                r.font.color.rgb = C_TEXT if ci == 0 else C_BODY

    _add_rect(s4, 0.65, 6.28, 12.03, 0.62, fill_color=C_PANEL, border_color=C_BORDER)
    _add_text(
        s4,
        0.82,
        6.36,
        11.7,
        0.48,
        "Ghi chú định lượng: Mức 54 GB của mô hình 27 tỷ tham số là dung lượng tối thiểu khi chỉ nạp trọng số ở chuẩn 16-bit. Bộ nhớ sử dụng thực tế khi huấn luyện bao gồm thêm đạo hàm, trạng thái tối ưu và dữ liệu trung gian.",
        size=11,
        color=C_MUTED,
    )

    # =========================================================================
    # SLIDE 5 — LOI THE 3: TOC DO XU LY VA DIEN NANG DO THUC TE
    # =========================================================================
    s5 = _new_slide(prs)
    _add_header_and_footer(
        s5,
        5,
        total_slides,
        "Lợi thế 3 — Tốc độ xử lý và năng lượng",
        "Hiệu năng đo thực tế trên NVIDIA A100 80 GB (Qwen3.5-9B, 20 bước)",
        "Tốc độ xử lý giữ ổn định khi tăng gấp đôi độ dài văn bản từ 2.048 lên 4.096 đơn vị từ.",
    )
    s5.shapes.add_picture(str(ASSETS_DIR / "chart_vi_2_speed_power.png"), Inches(0.65), Inches(1.56), width=Inches(12.03), height=Inches(3.65))

    cards_s5 = [
        (C_LBLUE, "TỐC ĐỘ Ở 2.048 ĐƠN VỊ TỪ", "2.280,9 / giây", "Thời gian trung bình 0,90 giây mỗi bước; tổng điện năng 20 bước là 1,32 Wh."),
        (C_GREEN, "TỐC ĐỘ Ở 4.096 ĐƠN VỊ TỪ", "2.236,8 / giây", "Độ dài văn bản tăng gấp đôi, thông lượng giữ mức 98,1%; thời gian 1,83 giây/bước."),
        (C_AMBER, "CÔNG SUẤT & ĐỌC Ổ CỨNG", "266 W | 1.589 MB/s", "Công suất ổn định dưới ngưỡng 300 W; tốc độ đọc dữ liệu ổ cứng đạt 1.589 MB/s."),
    ]
    w5 = 3.84
    g5 = 0.255
    for i, (col, lbl, val, det) in enumerate(cards_s5):
        _add_metric_card(s5, 0.65 + i * (w5 + g5), 5.36, w5, 1.55, accent=col, label=lbl, value=val, detail=det)

    # =========================================================================
    # SLIDE 6 — KET QUA HUAN LUYEN THUC TE
    # =========================================================================
    s6 = _new_slide(prs)
    _add_header_and_footer(
        s6,
        6,
        total_slides,
        "Kết quả thực nghiệm — Huấn luyện",
        "Quá trình giảm sai số huấn luyện thực tế trên NVIDIA A100 80 GB",
        "Đo trực tiếp hai giai đoạn liên tiếp trên dữ liệu y khoa chuẩn hóa: tinh chỉnh cấu trúc trả lời và chống bịa thông tin.",
    )
    s6.shapes.add_picture(str(ASSETS_DIR / "chart_vi_3_training_loss.png"), Inches(0.55), Inches(1.62), width=Inches(8.45))

    _add_info_card(
        s6, 9.18, 1.66, 3.50, 1.62,
        accent=C_LBLUE,
        heading="Giai đoạn 1 — Tinh chỉnh (10 bước)",
        body="• Sai số huấn luyện giảm: 2,138 → 1,078.\n• Độ chính xác từng từ: 60,8% → 75,4%.\n• Sai số tập kiểm định (221 ca): 1,202.",
        heading_size=12.5,
        body_size=11.5,
    )
    _add_info_card(
        s6, 9.18, 3.44, 3.50, 1.62,
        accent=C_GREEN,
        heading="Giai đoạn 2 — Chống bịa thông tin",
        body="• Tỷ lệ chọn phương án đúng căn cứ tăng từ 37,5% lên 100% sau 5 bước.\n• Sai số giảm còn 1,052; thời gian 19,2 giây.",
        heading_size=12.5,
        body_size=11.5,
    )
    _add_info_card(
        s6, 9.18, 5.22, 3.50, 1.62,
        accent=C_PURPLE,
        heading="Kiểm định độ chính xác kỹ thuật",
        body="• Sai số đồng bộ bản tham chiếu bước 0 bằng 0,0 (độ tương đồng 1,0).\n• Kiểm tra 50 cặp mẫu đầu vào: 0% mẫu lỗi.",
        heading_size=12.5,
        body_size=11.5,
    )

    # =========================================================================
    # SLIDE 7 — KET QUA KIEM THU DOC LAP
    # =========================================================================
    s7 = _new_slide(prs)
    _add_header_and_footer(
        s7,
        7,
        total_slides,
        "Kết quả thực nghiệm — Kiểm thử độc lập",
        "Đánh giá trên bộ câu hỏi thi y khoa độc lập (20 câu hỏi mẫu)",
        "Tập kiểm thử tách biệt hoàn toàn khỏi tập huấn luyện (đạt 7/7 tiêu chí chống rò rỉ dữ liệu, đã loại 618 mẫu trùng lặp).",
    )
    s7.shapes.add_picture(str(ASSETS_DIR / "chart_vi_4_eval_results.png"), Inches(0.55), Inches(1.62), width=Inches(8.35))

    _add_metric_card(
        s7, 9.12, 1.68, 3.56, 1.56,
        accent=C_GREEN,
        label="ĐÚNG ĐỊNH DẠNG DỮ LIỆU CHUẨN",
        value="90,0% → 95,0%",
        detail="Số câu trả lời lỗi cấu trúc giảm từ 2/20 xuống còn 1/20 sau giai đoạn huấn luyện ngắn.",
    )
    _add_metric_card(
        s7, 9.12, 3.42, 3.56, 1.56,
        accent=C_LBLUE,
        label="ĐỘ CHÍNH XÁC CHUYÊN MÔN",
        value="80,0%",
        detail="Đạt 16/20 câu hỏi thi y khoa đúng (khoảng tin cậy 95%: 60,0% – 95,0%).",
    )
    _add_metric_card(
        s7, 9.12, 5.16, 3.56, 1.62,
        accent=C_PURPLE,
        label="ĐỘ ỔN ĐỊNH ƯỚC LƯỢNG TIN CẬY",
        value="88,0%",
        detail="Độ lệch hiệu chuẩn đo được bằng 0,12 trên tập đánh giá độc lập.",
    )

    # =========================================================================
    # SLIDE 8 — KET QUA DUNG THU TRUC TIEP
    # =========================================================================
    s8 = _new_slide(prs)
    _add_header_and_footer(
        s8,
        8,
        total_slides,
        "Kết quả dùng thử thực tế",
        "Thử nghiệm hỏi đáp trực tiếp trên giao diện máy chủ NVIDIA A100 80 GB",
        "Câu hỏi thử nghiệm (PMID_14992556): Đánh giá khả năng đơn giản hóa quy trình phân tích dữ liệu đo pH thực quản 24 giờ.",
    )
    # Left: Real live screenshot framed tightly to its exact aspect ratio
    _add_rect(s8, 0.60, 1.88, 7.66, 4.04, fill_color=C_PANEL, border_color=C_BORDER)
    s8.shapes.add_picture(str(ASSETS_DIR / "live_trial_a100_cropped.png"), Inches(0.68), Inches(1.98), width=Inches(7.50))
    _add_text(
        s8, 0.65, 6.08, 7.55, 0.45,
        "Ảnh chụp trực tiếp giao diện hỏi đáp trên GPU NVIDIA A100 80 GB:\nbên trái là mô hình gốc (chưa huấn luyện), bên phải là mô hình sau huấn luyện.",
        size=10.5,
        color=C_MUTED,
    )

    # Right: Plain Vietnamese breakdown of what the user sees in the screenshot
    _add_info_card(
        s8, 8.48, 1.64, 4.20, 1.84,
        accent=C_AMBER,
        heading="Mô hình gốc — Trái (23,3 giây)",
        body="• Sinh đoạn văn bản dài vượt giới hạn độ dài phản hồi, bị cắt trước dấu đóng cấu trúc.\n"
             "• Hệ thống kiểm tra tự động ghi nhận lỗi định dạng và chưa xác minh được trích dẫn.",
        heading_size=13.0,
        body_size=11.8,
    )
    _add_info_card(
        s8, 8.48, 3.64, 4.20, 2.94,
        accent=C_GREEN,
        heading="Mô hình sau huấn luyện — Phải (42,5 giây*)",
        body="• Xuất hoàn chỉnh đúng định dạng dữ liệu chuẩn.\n"
             "• Phát hiện 2 kết quả trái chiều trong tóm tắt bài báo (bỏ bữa ăn khớp dữ liệu thủ công, nhưng bỏ thêm 2 giờ sau ăn gây 21%–50% âm tính giả).\n"
             "• Tự kích hoạt trạng thái từ chối kết luận đơn giản và trích dẫn chính xác 2 câu nguyên văn từ PMID_14992556.",
        heading_size=12.5,
        body_size=11.8,
    )
    _add_text(
        s8, 8.48, 6.64, 4.20, 0.32,
        "*42,5 giây đã bao gồm thời gian nạp trọng số lần đầu lên GPU.",
        size=9.5,
        color=C_MUTED,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slides)")
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
