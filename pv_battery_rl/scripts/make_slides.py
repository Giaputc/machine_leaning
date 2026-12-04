"""Tạo slide PowerPoint cho Đề tài 15.

Chạy từ thư mục gốc repo:
    python scripts/make_slides.py

Đầu ra:
    slides/de_tai_15.pptx
    slides/figures/seed_cost.png
    slides/figures/robustness.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGDIR = ROOT / "slides" / "figures"
OUT = ROOT / "slides" / "de_tai_15.pptx"
FIGDIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BG = RGBColor(246, 249, 250)
WHITE = RGBColor(255, 255, 255)
CARD = RGBColor(238, 245, 246)
TEAL_LIGHT = RGBColor(224, 242, 240)
INK = RGBColor(15, 39, 48)
MUTED = RGBColor(80, 103, 111)
TEAL = RGBColor(13, 148, 136)
TEAL_DARK = RGBColor(8, 89, 85)
AMBER = RGBColor(201, 145, 32)
ROSE = RGBColor(190, 70, 82)
PURPLE = RGBColor(103, 82, 150)
BLUE = RGBColor(45, 108, 170)
GREEN = RGBColor(33, 122, 92)
ORANGE = RGBColor(202, 100, 38)
LINE = RGBColor(207, 220, 224)
DARK_BG = RGBColor(8, 35, 43)

FONT = "Arial"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
ALGOS = [
    ("custom_ppo", "PPO tự cài", "custom_ppo_metrics.csv", RGBColor(190, 70, 82)),
    ("ppo", "PPO/SB3", "ppo_metrics.csv", ORANGE),
    ("sac", "SAC/SB3", "sac_metrics.csv", BLUE),
    ("residual_ppo", "Residual PPO", "residual_ppo_metrics.csv", GREEN),
    ("bc_ppo", "PPO + BC", "bc_ppo_metrics.csv", PURPLE),
]


def load_metrics() -> dict[str, pd.DataFrame]:
    out = {}
    for key, _, fname, _ in ALGOS:
        out[key] = pd.read_csv(RESULTS / fname, index_col=0)
    return out


def load_baselines() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "baselines_metrics.csv", index_col=0)


def mpl_color(c: RGBColor) -> str:
    """Chuyển RGBColor của python-pptx sang mã hex cho matplotlib."""
    return "#%02X%02X%02X" % (c[0], c[1], c[2])


def vn(x: float, nd: int = 3) -> str:
    """Định dạng số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{x:.{nd}f}".replace(".", ",")


def vns(x: float, nd: int = 3) -> str:
    """Định dạng số có dấu, kiểu Việt Nam."""
    return f"{x:+.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_seed_figure(metrics: dict[str, pd.DataFrame], baselines: pd.DataFrame) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.unicode_minus": False,
        }
    )
    rule = baselines.loc["rule", "adj_cost"] / 1e8
    lp = baselines.loc["lp_oracle", "adj_cost"] / 1e8
    mpc = baselines.loc["mpc_forecast", "adj_cost"] / 1e8
    no_bat = baselines.loc["no_battery", "adj_cost"] / 1e8

    fig, ax = plt.subplots(figsize=(11.6, 5.4), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    x = np.arange(len(ALGOS))
    jitter = np.linspace(-0.085, 0.085, 5)
    for i, (key, label, _, color) in enumerate(ALGOS):
        vals = metrics[key]["adj_cost"].to_numpy() / 1e8
        hex_color = mpl_color(color)
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=64,
            color=hex_color,
            edgecolor="white",
            linewidth=1.1,
            zorder=4,
            label=label,
        )
        mean = float(vals.mean())
        ax.hlines(mean, i - 0.18, i + 0.18, color=hex_color, lw=2.8, zorder=5)
        ax.text(
            i,
            mean + 0.018,
            vn(mean, 3),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=hex_color,
            zorder=6,
        )

    ax.axhline(no_bat, color="#7f8c8d", ls=(0, (3, 2)), lw=1.2, alpha=0.9, zorder=2)
    ax.text(
        len(ALGOS) - 0.42,
        no_bat - 0.015,
        f"no_battery {vn(no_bat, 3)}",
        color="#5f6f73",
        fontsize=8.5,
        ha="right",
        va="top",
        fontweight="bold",
    )
    ax.axhline(rule, color=mpl_color(ROSE), ls="--", lw=1.4, zorder=2)
    ax.text(
        len(ALGOS) - 0.42,
        rule + 0.012,
        f"rule {vn(rule, 3)}",
        color=mpl_color(ROSE),
        fontsize=9,
        ha="right",
        va="bottom",
        fontweight="bold",
    )
    ax.axhline(lp, color=mpl_color(GREEN), ls=":", lw=1.5, zorder=2)
    ax.text(
        0.02,
        lp - 0.045,
        f"LP oracle {vn(lp, 3)}",
        color=mpl_color(GREEN),
        fontsize=9,
        ha="left",
        va="top",
        fontweight="bold",
    )
    ax.axhline(mpc, color=mpl_color(MUTED), ls="-.", lw=1.1, alpha=0.85, zorder=2)
    ax.text(
        0.02,
        mpc + 0.012,
        f"MPC dự báo {vn(mpc, 3)}",
        color=mpl_color(MUTED),
        fontsize=8.5,
        ha="left",
        va="bottom",
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([a[1].replace(" ", "\n", 1) if a[1] == "PPO tự cài" else a[1] for a in ALGOS], fontsize=10)
    ax.set_ylabel("adj_cost (×10⁸ đ)", fontsize=10)
    ax.set_ylim(4.42, 5.38)
    ax.grid(axis="y", color="#dce7e9", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#b9cbd0")
    ax.spines["bottom"].set_color("#b9cbd0")
    ax.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        frameon=False,
        fontsize=8.3,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    ax.set_title(
        "Mỗi chấm là một seed; đường ngang là trung bình 5 seed",
        fontsize=11.5,
        color="#213b43",
        pad=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out = FIGDIR / "seed_cost.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_robustness_figure() -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.unicode_minus": False,
        }
    )
    rob = pd.read_csv(RESULTS / "robustness_summary.csv")
    raw = pd.read_csv(RESULTS / "robustness.csv")

    sigmas = [0, 0.1, 0.15, 0.2, 0.3]
    curves = [
        ("custom_ppo", "PPO tự cài", RGBColor(190, 70, 82)),
        ("ppo", "PPO/SB3", ORANGE),
        ("sac", "SAC", BLUE),
        ("residual_ppo", "Residual", GREEN),
        ("bc_ppo", "PPO+BC", PURPLE),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.8),
        dpi=200,
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )
    fig.patch.set_facecolor("white")
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#b9cbd0")
        ax.spines["bottom"].set_color("#b9cbd0")
        ax.grid(axis="y", color="#dce7e9", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)

    for key, label, color in curves:
        vals = []
        for s in sigmas:
            row = rob[(rob["scenario"] == f"sigma={s}") & (rob["algo"] == key)]
            vals.append(float(row["saving_mean"].iloc[0]))
        ax1.plot(
            sigmas,
            vals,
            marker="o",
            ms=5,
            lw=2,
            color=mpl_color(color),
            label=label,
        )

    ax1.axhline(0, color="#9aaeb4", lw=0.8)
    ax1.set_xlabel("Độ lệch chuẩn nhiễu dự báo σ", fontsize=9.5)
    ax1.set_ylabel("Tỷ lệ tiết kiệm / LP", fontsize=9.5)
    ax1.set_ylim(-0.30, 0.95)
    ax1.set_xticks(sigmas)
    ax1.legend(ncol=2, fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.02))
    ax1.set_title(
        "Nhiễu dự báo: residual/BC gần như phẳng",
        fontsize=10.5,
        color="#213b43",
        fontweight="bold",
        pad=12,
    )

    t = raw[raw["scenario"] == "tariff_2026_zero_shot"]
    rob_t = rob[rob["scenario"] == "tariff_2026_zero_shot"]
    order = [
        ("rule", "Rule", MUTED),
        ("mpc_forecast", "MPC", TEAL),
        ("residual_ppo", "Residual", GREEN),
        ("bc_ppo", "PPO+BC", PURPLE),
        ("sac", "SAC", BLUE),
    ]
    labels, vals, colors = [], [], []
    for algo, label, color in order:
        row = rob_t[rob_t["algo"] == algo]
        if len(row):
            val = float(row["saving_mean"].iloc[0])
        else:
            # baseline deterministic in raw csv
            raw_row = t[t["algo"] == algo]
            val = float(raw_row["saving_ratio_vs_LP"].mean())
        labels.append(label)
        vals.append(val)
        colors.append(mpl_color(color))

    bars = ax2.bar(labels, vals, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Tỷ lệ tiết kiệm / LP", fontsize=9.5)
    ax2.set_title(
        "Giá 2026 zero-shot: MPC vượt lên",
        fontsize=10.5,
        color="#213b43",
        fontweight="bold",
        pad=12,
    )
    for bar, val in zip(bars, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            vn(val, 3),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#213b43",
        )
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.annotate(
        f"MPC {vn(vals[1], 3)}",
        xy=(1, vals[1]),
        xytext=(1.35, min(0.96, vals[1] - 0.07)),
        fontsize=8.2,
        color="#085955",
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#085955", lw=1),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGDIR / "robustness.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# PowerPoint helpers
# ---------------------------------------------------------------------------
def add_rect(slide, x, y, w, h, color, line=None, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(0.8)
    shape.shadow.inherit = False
    return shape


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    size=16,
    bold=False,
    color=INK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    font=FONT,
    line_spacing=1.05,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_rich_runs(p, text, size=13, color=INK, base_bold=False):
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = base_bold or (i % 2 == 1)
        r.font.color.rgb = color


def add_rich_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    size=13,
    color=INK,
    bold=False,
    line_spacing=1.2,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        add_rich_runs(p, line, size=size, color=color, base_bold=bold)
    return box


def add_bullets(
    slide,
    x,
    y,
    w,
    h,
    items,
    size=13,
    color=INK,
    bullet_color=TEAL,
    space_after=4,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.05
        r0 = p.add_run()
        r0.text = "•  "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = bullet_color
        add_rich_runs(p, item, size=size, color=color)
    return box


def add_card(
    slide,
    x,
    y,
    w,
    h,
    title=None,
    bullets=None,
    accent=TEAL,
    title_size=14,
    body_size=12,
    fill=WHITE,
):
    add_rect(slide, x, y, w, h, fill, line=LINE, rounded=True)
    add_rect(slide, x, y + 0.16, 0.06, h - 0.32, accent, rounded=False)
    if title:
        add_text(slide, x + 0.22, y + 0.14, w - 0.4, 0.3, title, title_size, True, accent)
    if bullets:
        add_bullets(
            slide,
            x + 0.22,
            y + (0.52 if title else 0.18),
            w - 0.4,
            h - (0.62 if title else 0.28),
            bullets,
            size=body_size,
            bullet_color=accent,
            space_after=3,
        )


def add_kpi(slide, x, y, w, h, label, value, hint=None, color=TEAL):
    add_rect(slide, x, y, w, h, WHITE, line=LINE, rounded=True)
    add_text(slide, x + 0.16, y + 0.12, w - 0.32, 0.25, label, 9, True, MUTED)
    add_text(slide, x + 0.16, y + 0.38, w - 0.32, 0.45, value, 22, True, color)
    if hint:
        add_text(slide, x + 0.16, y + 0.88, w - 0.32, 0.28, hint, 8.5, False, MUTED)


def add_header(slide, section, title, num, timing=None):
    add_rect(slide, 0, 0, 13.333, 0.09, TEAL, rounded=False)
    add_text(slide, 0.62, 0.28, 10.6, 0.28, section.upper(), 9.5, True, TEAL)
    add_text(slide, 11.9, 0.28, 0.65, 0.28, f"{num:02d}", 9.5, True, MUTED, align=PP_ALIGN.RIGHT)
    add_text(slide, 0.62, 0.56, 12.0, 0.82, title, 27, True, INK)
    if timing:
        add_text(slide, 10.9, 0.28, 0.9, 0.28, timing, 9, False, MUTED, align=PP_ALIGN.RIGHT)


def add_footer(slide, timing):
    add_rect(slide, 0.62, 7.04, 12.1, 0.012, LINE, rounded=False)
    add_text(slide, 0.62, 7.12, 8.4, 0.22, "Đề tài 15 · Pin–PV–TOU · 5 seed", 8.5, False, MUTED)
    add_text(slide, 9.0, 7.12, 3.72, 0.22, timing, 8.5, False, MUTED, align=PP_ALIGN.RIGHT)


def add_note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_table(
    slide,
    data,
    x,
    y,
    w,
    h,
    col_widths,
    font_size=10,
    header=True,
    highlight_rows=(),
    align=None,
):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)
    for r in range(rows):
        table.rows[r].height = Inches(h / rows)
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = str(data[r][c])
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0 and header:
                cell.fill.fore_color.rgb = TEAL_DARK
            elif r in highlight_rows:
                cell.fill.fore_color.rgb = TEAL_LIGHT
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else CARD
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.RIGHT if (align and align[c] == "r") else PP_ALIGN.LEFT
                for run in p.runs:
                    run.font.name = FONT
                    run.font.size = Pt(font_size)
                    run.font.bold = r == 0
                    run.font.color.rgb = WHITE if r == 0 else INK
    return table


def add_picture_fit(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    left = x + (w - pw) / 2
    top = y + (h - ph) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(pw), Inches(ph))


# ---------------------------------------------------------------------------
# Build deck
# ---------------------------------------------------------------------------
def build_deck(seed_fig: Path, robustness_fig: Path) -> None:
    metrics = load_metrics()
    b = load_baselines()
    no_batt = b.loc["no_battery", "adj_cost"] / 1e8
    rule = b.loc["rule", "adj_cost"] / 1e8
    mpc = b.loc["mpc_forecast", "adj_cost"] / 1e8
    lp = b.loc["lp_oracle", "adj_cost"] / 1e8
    headroom = (no_batt - lp) / no_batt * 100
    rule_share = (no_batt - rule) / (no_batt - lp) * 100
    residual_mean = metrics["residual_ppo"]["adj_cost"].mean() / 1e8
    sac_mean = metrics["sac"]["adj_cost"].mean() / 1e8
    sac_std = metrics["sac"]["adj_cost"].std(ddof=1) / 1e8
    residual_gap = (residual_mean / rule - 1) * 100
    sac_gap = (sac_mean / rule - 1) * 100
    custom_min = metrics["custom_ppo"]["adj_cost"].min() / 1e8
    custom_max = metrics["custom_ppo"]["adj_cost"].max() / 1e8
    custom_std = metrics["custom_ppo"]["adj_cost"].std(ddof=1) / 1e8
    residual_best = metrics["residual_ppo"]["adj_cost"].min() / 1e8
    residual_best_gap = (residual_best / rule - 1) * 100

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # 1. Title
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, DARK_BG, rounded=False)
    add_rect(s, 0, 0, 0.16, 7.5, TEAL, rounded=False)
    add_text(s, 0.9, 0.8, 6.0, 0.3, "ĐỀ TÀI 15 · HỌC TĂNG CƯỜNG", 10, True, RGBColor(153, 246, 228))
    add_text(
        s,
        0.9,
        1.45,
        8.15,
        2.2,
        "Tối ưu chính sách có miền tin cậy cho điều khiển Pin – PV",
        39,
        True,
        WHITE,
        line_spacing=1.03,
    )
    add_text(
        s,
        0.9,
        3.85,
        7.5,
        1.0,
        "PPO, SAC và Actor–Critic cho điều khiển liên tục\n"
        "Ứng dụng: pin lưu trữ + PV mái nhà theo biểu giá TOU Việt Nam",
        15,
        False,
        RGBColor(190, 218, 216),
        line_spacing=1.3,
    )
    chips = [("5 seed", 0.9), ("CU-BEMS proxy", 2.45), ("10 phút", 4.35), ("04/12/2026", 5.55)]
    for text, x in chips:
        add_rect(s, x, 5.25, 1.45, 0.38, RGBColor(16, 65, 70), line=RGBColor(45, 120, 118), rounded=True)
        add_text(s, x, 5.32, 1.45, 0.24, text, 9, True, RGBColor(153, 246, 228), align=PP_ALIGN.CENTER)
    add_text(
        s,
        0.9,
        6.55,
        9.0,
        0.3,
        "Báo cáo bài tập lớn · Nhóm sinh viên thực hiện",
        9.5,
        False,
        RGBColor(150, 180, 180),
    )
    add_note(
        s,
        "Chào thầy/cô và các bạn. Mình trình bày đề tài 15 trong khoảng 10 phút. "
        "Trọng tâm không phải khoe thuật toán, mà là trả lời: với dư địa tiết kiệm nhỏ như thế này, "
        "RL có thực sự vượt được rule không? Kết quả ngắn gọn: RL thuần chưa vượt rule; "
        "residual ổn định hơn nhưng vẫn thua rule 5/5 seed, và là phân tích hậu kiểm.",
    )

    # ------------------------------------------------------------------
    # 2. Bài toán và dư địa (1 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "01 · Bài toán và dư địa", "Dư địa tiết kiệm chỉ 7,9% — rule đã chiếm phần lớn", 2, "1 phút")
    add_footer(s, "1 phút")

    add_kpi(s, 0.62, 1.62, 2.65, 1.22, "Nguồn phát", "PV mái nhà", "12.669 giờ · CU-BEMS + Open-Meteo", TEAL)
    add_kpi(s, 3.42, 1.62, 2.65, 1.22, "Thiết bị", "Pin 300 kWh", "P 100 kW · η 0,95 · κ 500 đ/kWh", TEAL)
    add_kpi(s, 6.22, 1.62, 2.65, 1.22, "Biểu giá", "TOU", "cao điểm / bình thường / thấp điểm", TEAL)

    add_rect(s, 9.18, 1.55, 3.55, 4.42, TEAL_DARK, rounded=True)
    add_text(s, 9.45, 1.82, 3.0, 0.28, "DƯ ĐỊA LÝ THUYẾT", 9.5, True, RGBColor(153, 246, 228))
    add_text(s, 9.45, 2.22, 3.0, 0.75, "7,9%", 42, True, WHITE)
    add_text(s, 9.45, 3.02, 3.0, 0.28, "LP oracle so với không pin", 10, False, RGBColor(190, 218, 216))
    add_rect(s, 9.45, 3.52, 3.0, 0.012, RGBColor(45, 120, 118), rounded=False)
    add_text(s, 9.45, 3.72, 3.0, 0.28, "Rule đã chiếm 88,2%", 12, True, RGBColor(153, 246, 228))
    add_text(s, 9.45, 4.08, 3.0, 0.28, "Residual chiếm 85,7%", 11, False, RGBColor(190, 218, 216))
    add_text(s, 9.45, 4.48, 3.0, 0.7, "Phần còn lại cho RL\nchỉ khoảng 11,8%", 11, True, WHITE, line_spacing=1.2)
    add_text(s, 9.45, 5.35, 3.0, 0.35, "4,869 → 4,485 ×10⁸ đ", 9, False, RGBColor(190, 218, 216))

    add_table(
        s,
        [
            ["Mốc", "adj_cost", "Tiết kiệm / LP", "Ý nghĩa"],
            ["Không pin", vn(no_batt, 3), "0,000", "Mốc trên"],
            ["Rule", vn(rule, 3), "0,882", "Đã lấy phần lớn dư địa"],
            ["MPC dự báo", vn(mpc, 3), "0,794", "Kém rule"],
            ["LP oracle", vn(lp, 3), "1,000", "Cận dưới lý thuyết"],
        ],
        0.62,
        3.15,
        8.35,
        2.25,
        [1.55, 1.45, 1.75, 3.6],
        font_size=9.5,
        highlight_rows=(2, 4),
        align=["l", "r", "r", "l"],
    )
    add_text(s, 0.62, 5.62, 8.35, 0.55, "Đơn vị adj_cost: ×10⁸ đ. LP biết trước load/PV/giá nên chỉ là cận dưới, không phải baseline công bằng.", 8.5, False, MUTED)
    add_text(s, 0.62, 6.28, 8.35, 0.38, "Vì dư địa nhỏ, chênh lệch 0,1% và độ phân tán giữa seed đã có ý nghĩa.", 11, True, TEAL_DARK)
    add_note(
        s,
        "Bài toán: pin + PV + biểu giá TOU. Điểm quan trọng nhất là dư địa không lớn: "
        "LP biết trước tương lai chỉ giảm 7,9% so với không pin. Rule đã lấy 88,2% dư địa đó. "
        "Vì vậy đừng kỳ vọng RL tạo ra khác biệt lớn; mọi so sánh phải đọc theo % và theo seed.",
    )

    # ------------------------------------------------------------------
    # 3. Dữ liệu và giả định (1 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "02 · Dữ liệu và giả định", "Bangkok là proxy; biểu giá và cách chia thời gian quyết định bài toán", 3, "1 phút")
    add_footer(s, "1 phút")

    add_card(
        s,
        0.62,
        1.55,
        3.9,
        1.55,
        "CU-BEMS Bangkok (2018–2019)",
        [
            "**12.669 giờ hợp lệ** / 13.176 (3,85% thiếu)",
            "≈ 75,4 tuần; một tòa nhà đại học",
            "Dùng làm **proxy + transferability**",
        ],
        TEAL,
        body_size=10.5,
    )
    add_card(
        s,
        0.62,
        3.25,
        3.9,
        1.55,
        "Open-Meteo + PV regression",
        [
            "Bức xạ, nhiệt độ theo giờ",
            "PV regression: **MAE 0,070 kW**",
            "RMSE 0,128 kW · nRMSE 0,0019",
        ],
        BLUE,
        body_size=10.5,
    )
    add_card(
        s,
        0.62,
        4.95,
        3.9,
        1.6,
        "Biểu giá lịch sử",
        [
            "**QĐ 4495/QĐ-BCT** đến 19/03/2019",
            "**QĐ 648/QĐ-BCT** từ 20/03/2019",
            "TOU: cao điểm / bình thường / thấp điểm",
        ],
        AMBER,
        body_size=10.5,
    )

    add_text(s, 4.85, 1.55, 7.8, 0.3, "Chia theo thời gian — không dùng test để tuning", 13, True, TEAL_DARK)
    add_table(
        s,
        [
            ["Tập", "Khoảng thời gian", "Số giờ", "Vai trò"],
            ["Train", "2018-07-01 00:00 → 2019-06-03 10:00", "7.601", "Huấn luyện"],
            ["Validation", "2019-06-03 11:00 → 2019-09-17 09:00", "2.534", "Tuning nhẹ"],
            ["Test", "2019-09-17 10:00 → 2019-12-31 23:00", "2.534", "Đánh giá cuối"],
        ],
        4.85,
        1.95,
        7.85,
        2.15,
        [1.15, 4.15, 1.0, 1.55],
        font_size=9.2,
        highlight_rows=(3,),
        align=["l", "l", "r", "l"],
    )
    add_text(s, 4.85, 4.28, 7.85, 0.55, "Tỉ lệ 60/20/20 theo thời gian; validation chỉ dùng cho tuning, test giữ kín đến cuối.", 9, False, MUTED)
    add_rect(s, 4.85, 4.95, 7.85, 1.6, WHITE, line=LINE, rounded=True)
    add_text(s, 5.05, 5.12, 7.4, 0.3, "Giá 2026 (QĐ 2892 / QĐ 963)", 12, True, AMBER)
    add_rich_text(
        s,
        5.05,
        5.48,
        7.4,
        0.9,
        "Chỉ dùng cho **robustness zero-shot**, không huấn luyện lại.\n"
        "Bình thường 2.829 · thấp điểm 1.577 · cao điểm 4.924 đ/kWh.",
        size=10,
        color=INK,
        line_spacing=1.3,
    )
    add_text(s, 5.05, 6.18, 7.4, 0.25, "Cao điểm 17:30–22:30 T2–T7; Chủ nhật không cao điểm.", 8.5, False, MUTED)
    add_note(
        s,
        "Dữ liệu Bangkok chỉ là proxy: chưa có bộ phụ tải tòa nhà Việt Nam đủ dài và có consent. "
        "Biểu giá dùng đúng lịch sử QĐ 4495 và QĐ 648; chia 60/20/20 theo thời gian, test để cuối. "
        "Giá 2026 chỉ là kịch bản zero-shot, không dùng để huấn luyện.",
    )

    # ------------------------------------------------------------------
    # 4. Bài toán RL (1,5 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "03 · Bài toán RL", "Quan sát – hành động – reward; LP oracle là cận dưới", 4, "1,5 phút")
    add_footer(s, "1,5 phút")

    col_w = 3.9
    xs = [0.62, 4.72, 8.82]
    titles = ["Quan sát", "Hành động", "Reward"]
    accents = [TEAL, BLUE, AMBER]
    bodies = [
        [
            "Phụ tải, PV, giá TOU, SoC",
            "Dự báo load/PV **6 giờ**",
            "**s ∈ ℝ^(7 + 2H)**",
            "load_hat nhân quả; pv_hat oracle",
        ],
        [
            "**p ∈ [−100, 100] kW**",
            "Cắt theo SoC **10–90%**",
            "Công suất 100 kW · η 0,95",
            "Hao mòn κ = 500 đ/kWh",
        ],
        [
            "**r = −(cost − v_term·ΔSoC)/scale**",
            "cost = điện + hao mòn",
            "Phạt/credit SoC cuối kỳ",
            "Tổng reward = −chi phí hiệu chỉnh",
        ],
    ]
    for x, title, accent, body in zip(xs, titles, accents, bodies):
        add_card(s, x, 1.55, col_w, 2.35, title, body, accent, body_size=10.5)

    add_card(
        s,
        0.62,
        4.18,
        5.95,
        2.2,
        "PPO tự cài — từ Phần A",
        [
            "MLP policy Gauss + value; GAE; clipped surrogate",
            "Chuẩn hoá value target; ratio/log-prob nhất quán với action thực thi (custom PPO)",
            "Kiểm thử: 10/10 test pipeline (OK 0–9)",
        ],
        ROSE,
        body_size=10.5,
    )
    add_card(
        s,
        6.77,
        4.18,
        5.95,
        2.2,
        "Cận LP — từ B.6",
        [
            "LP biết trước load/PV/giá → **cận dưới lý thuyết**",
            "Không phải baseline công bằng; dùng để chuẩn hoá % tiết kiệm",
            "Mọi policy đều có adj_cost ≥ LP oracle",
        ],
        GREEN,
        body_size=10.5,
    )
    add_note(
        s,
        "Quan sát gồm load, PV, giá, SoC và dự báo 6 giờ. Hành động là công suất sạc/xả liên tục, "
        "bị cắt theo SoC và công suất. Reward là âm chi phí hiệu chỉnh, có credit/penalty cho SoC cuối. "
        "PPO tự cài lấy từ Phần A; LP oracle từ B.6 là cận dưới, không phải baseline công bằng.",
    )

    # ------------------------------------------------------------------
    # 5. Chuẩn so sánh và tác tử (1,5 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "04 · Chuẩn so sánh và tác tử", "4 baseline, 3 tác tử RL, 5 seed — tuning chỉ trên validation", 5, "1,5 phút")
    add_footer(s, "1,5 phút")

    add_table(
        s,
        [
            ["Nhóm", "Tác tử", "Ngân sách", "Vai trò"],
            ["Baseline", "Không pin", "—", "Mốc trên"],
            ["Baseline", "Rule kinh nghiệm", "—", "Rule prior mạnh"],
            ["Baseline", "MPC dự báo", "—", "Dùng dự báo"],
            ["Baseline", "LP oracle", "—", "Cận dưới"],
            ["RL", "PPO tự cài", "300k bước", "Kiểm chứng Phần A"],
            ["RL", "PPO/SB3", "300k bước", "Đối chứng thư viện"],
            ["RL", "SAC/SB3", "150k bước", "Off-policy, 5 seed"],
            ["Hậu kiểm", "Residual PPO", "300k bước", "Rule prior + RL"],
            ["Hậu kiểm", "PPO + BC", "300k bước", "BC rồi PPO"],
        ],
        0.62,
        1.55,
        7.5,
        4.85,
        [1.05, 2.35, 1.35, 2.75],
        font_size=9.2,
        highlight_rows=(5, 6, 7, 8, 9),
        align=["l", "l", "r", "l"],
    )
    add_card(
        s,
        8.35,
        1.55,
        4.35,
        1.35,
        "5 seed / tác tử",
        ["Trung bình ± độ lệch chuẩn", "Test 2.534 giờ", "Không chọn seed tốt nhất"],
        TEAL,
        body_size=10,
    )
    add_card(
        s,
        8.35,
        3.05,
        4.35,
        1.35,
        "Tuning",
        ["Chỉ trên validation", "clip range, entropy, LR, train freq", "Test giữ kín"],
        BLUE,
        body_size=10,
    )
    add_card(
        s,
        8.35,
        4.55,
        4.35,
        1.85,
        "Tính công bằng",
        [
            "Cùng split, cùng test, cùng metric",
            "Provenance: commit + seed + bước train",
            "SAC 150k cập nhật gradient; PPO 300k bước",
        ],
        AMBER,
        body_size=10,
    )
    add_rect(s, 0.62, 6.55, 12.1, 0.32, RGBColor(255, 247, 232), line=RGBColor(240, 210, 160), rounded=True)
    add_text(s, 0.78, 6.62, 11.8, 0.2, "Residual/BC thêm sau khi thấy test → chỉ là phân tích hậu kiểm, không dùng để chọn mô hình.", 8.8, True, RGBColor(140, 90, 20))
    add_note(
        s,
        "Baseline gồm không pin, rule, MPC dự báo và LP oracle. Tác tử RL gồm PPO tự cài, PPO/SB3 và SAC/SB3, "
        "mỗi tác tử 5 seed. Tuning chỉ trên validation. Residual và BC là biến thể hậu kiểm, thêm sau khi đã thấy test, "
        "nên phải nói rõ để không overclaim.",
    )

    # ------------------------------------------------------------------
    # 6. Kết quả — hình theo seed (1,25 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "05 · Kết quả", "Nhìn theo seed: PPO lưỡng cực, SAC co cụm, residual sát rule", 6, "2,5 phút (1/2)")
    add_footer(s, "2,5 phút (1/2)")
    add_picture_fit(s, seed_fig, 0.62, 1.55, 12.1, 5.05)
    add_text(s, 0.62, 6.65, 12.1, 0.25, "Nguồn: results/*_metrics.csv · mỗi chấm là một seed; đường ngang là trung bình; nét đứt là rule/LP.", 8.3, False, MUTED)
    add_note(
        s,
        "Hình này là điểm quan trọng nhất. Mỗi chấm là một seed. PPO tự cài trải từ 4,67 đến 5,32; "
        "có seed tệ hơn cả không pin. PPO/SB3 cũng lưỡng cực: hai seed tốt quanh 4,55, ba seed gần 4,87. "
        "SAC co cụm 4,58–4,65 nhưng vẫn trên rule. Residual/BC sát rule nhưng tất cả đều trên rule.",
    )

    # ------------------------------------------------------------------
    # 7. Kết quả — ba điểm (1,25 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "05 · Kết quả", "Ba điểm cần nhớ", 7, "2,5 phút (2/2)")
    add_footer(s, "2,5 phút (2/2)")

    add_card(
        s,
        0.62,
        1.55,
        3.9,
        2.5,
        "1 · Dư địa nhỏ",
        [
            f"LP chỉ **{vn(headroom, 1)}%** so với không pin",
            f"Rule đã lấy **{vn(rule_share, 1)}%** dư địa",
            "Residual lấy 85,7%; SAC 67,9%",
            "Chênh lệch 0,1% đã có ý nghĩa",
        ],
        TEAL,
        body_size=10.5,
    )
    add_card(
        s,
        4.72,
        1.55,
        3.9,
        2.5,
        "2 · PPO lưỡng cực",
        [
            f"PPO tự cài: **{vn(custom_min, 2)} – {vn(custom_max, 2)}** ×10⁸",
            f"Độ lệch chuẩn **{vn(custom_std, 2)}** ×10⁸",
            "Có seed tốt, có seed tệ hơn không pin",
            "PPO/SB3 cũng 2 tốt / 3 xấu",
        ],
        ROSE,
        body_size=10.5,
    )
    add_card(
        s,
        8.82,
        1.55,
        3.9,
        2.5,
        "3 · Residual thua rule 5/5 seed",
        [
            f"Residual TB **{vn(residual_mean, 3)}** vs rule **{vn(rule, 3)}**",
            f"TB cao hơn rule **{vns(residual_gap, 2)}%**",
            f"Seed tốt nhất chỉ **{vns(residual_best_gap, 4)}%**",
            "Không seed nào vượt rule",
        ],
        GREEN,
        body_size=10.2,
    )

    add_rect(s, 0.62, 4.35, 12.1, 0.95, RGBColor(255, 247, 232), line=RGBColor(240, 210, 160), rounded=True)
    add_text(s, 0.82, 4.5, 11.7, 0.28, "Lưu ý phương pháp", 11, True, RGBColor(140, 90, 20))
    add_text(s, 0.82, 4.82, 11.7, 0.35, "Residual/BC được thêm sau khi đã quan sát test — không phải mô hình chọn trước. Vì vậy không dùng để tuyên bố thắng rule.", 9.2, False, RGBColor(120, 80, 20))
    add_text(s, 0.62, 5.6, 12.1, 0.9, f"SAC TB {vn(sac_mean, 3)} ± {vn(sac_std, 3)} ×10⁸; cao hơn rule {vns(sac_gap, 2)}% chi phí. "
             "SAC ổn định hơn PPO nhưng vẫn chưa vượt rule.", 11, True, TEAL_DARK, line_spacing=1.3)
    add_note(
        s,
        "Ba điểm: một, dư địa nhỏ, LP chỉ 7,9%, rule đã lấy 88,2%. Hai, PPO lưỡng cực, có seed tốt có seed tệ hơn không pin. "
        "Ba, residual gần rule nhưng thua rule 5/5 seed; seed tốt nhất chỉ cao hơn 0,002%. "
        "Nhấn mạnh: residual/BC thêm sau khi thấy test, nên chỉ là phân tích hậu kiểm, không dùng để chọn mô hình.",
    )

    # ------------------------------------------------------------------
    # 8. Chẩn đoán (1 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "06 · Chẩn đoán", "Vì sao PPO yếu? Ba quan sát, nguyên nhân còn là giả thuyết", 8, "1 phút")
    add_footer(s, "1 phút")

    add_card(
        s,
        0.62,
        1.55,
        3.9,
        2.55,
        "Seed đứng yên",
        [
            "PPO/SB3 seed 0 & 3: **4,872**",
            "cycles **0,19**; gần như không sạc/xả",
            "SoC cuối 30 — kẹt biên dưới",
            "Policy sụp về hành động gần 0",
        ],
        MUTED,
        body_size=10.5,
    )
    add_card(
        s,
        4.72,
        1.55,
        3.9,
        2.55,
        "Bão hòa / cắt biên",
        [
            "Nhiều seed kẹt SoC **30 / 270**",
            "clip_fraction **0,49–0,87**",
            "Action lớn, ít điều chỉnh mịn",
            "PPO tự cài seed 2 tệ nhất: 5,322",
        ],
        ROSE,
        body_size=10.5,
    )
    add_card(
        s,
        8.82,
        1.55,
        3.9,
        2.55,
        "Phạt cuối kỳ",
        [
            "terminal_adj **+2,996×10⁵** ở seed tệ",
            "Kết thúc ở SoC thấp → bị phạt",
            "Policy có thể né phạt bằng cách giữ pin",
            "Nhưng đánh đổi chi phí điện",
        ],
        AMBER,
        body_size=10.5,
    )

    add_rect(s, 0.62, 4.42, 12.1, 1.15, RGBColor(238, 245, 246), line=LINE, rounded=True)
    add_text(s, 0.82, 4.58, 11.7, 0.3, "Đây là quan sát chẩn đoán, chưa đủ để khẳng định nhân quả.", 12, True, TEAL_DARK)
    add_text(s, 0.82, 4.95, 11.7, 0.45, "Cần ablation: reward scale, terminal value, action clip, entropy, số bước cập nhật. Nguyên nhân còn là giả thuyết.", 9.5, False, MUTED)
    add_text(s, 0.62, 5.9, 12.1, 0.7, "Hệ quả: không nên kết luận “PPO kém” nói chung — chỉ kết luận trong cấu hình này, ngân sách này, 5 seed này.", 11, True, INK)
    add_note(
        s,
        "Chẩn đoán có ba quan sát: seed đứng yên với cycles gần 0; bão hòa/cắt biên với clip fraction 0,49–0,87; "
        "phạt cuối kỳ dương ở seed tệ. Nhưng đây mới là quan sát, nguyên nhân còn là giả thuyết. "
        "Cần ablation trước khi kết luận PPO kém nói chung.",
    )

    # ------------------------------------------------------------------
    # 9. Độ bền và giới hạn (1,5 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "07 · Độ bền và giới hạn", "Nhiễu dự báo ít ảnh hưởng; giá 2026 làm MPC vượt lên", 9, "1,5 phút")
    add_footer(s, "1,5 phút")
    add_picture_fit(s, robustness_fig, 0.62, 1.5, 12.1, 4.2)
    add_text(s, 0.62, 5.78, 12.1, 0.22, "Nguồn: results/robustness_summary.csv và results/robustness.csv. Giá 2026 là zero-shot, chưa huấn luyện lại.", 8.2, False, MUTED)
    add_text(s, 0.62, 6.02, 5.9, 0.32, "Nhiễu σ: SAC 0,693 → 0,642; residual/BC gần như phẳng.", 10.2, True, TEAL_DARK)
    add_text(s, 6.75, 6.02, 6.0, 0.32, "Giá 2026: MPC 0,909 > BC 0,780 > rule 0,769 > residual 0,759 > SAC 0,612.", 10.2, True, ROSE)
    add_rect(s, 0.62, 6.38, 12.1, 0.42, RGBColor(255, 247, 232), line=RGBColor(240, 210, 160), rounded=True)
    add_text(s, 0.78, 6.45, 11.8, 0.28, "Caveat: pv_hat là oracle có nhiễu (upper bound) · train có 9 khoảng trống >1h (lớn nhất 469h) · custom PPO dùng xấp xỉ GAE truncation giữa buffer.", 8.2, True, RGBColor(140, 90, 20))
    add_note(
        s,
        "Với nhiễu dự báo, SAC giảm khoảng 5 điểm phần trăm saving; residual/BC gần như phẳng vì dùng rule prior. "
        "Với giá 2026 zero-shot, MPC vượt lên rõ rệt: 0,909 so với residual 0,759 và BC 0,780. "
        "Giới hạn: proxy Bangkok, một tòa nhà, chưa có dữ liệu Việt Nam, chưa hiệu chuẩn biến tần; pv_hat là oracle có nhiễu nên kết quả là upper bound; train có 9 khoảng trống >1h (lớn nhất 469h); custom PPO dùng xấp xỉ GAE truncation giữa buffer; 5 seed, chưa thử nghiệm phần cứng.",
    )

    # ------------------------------------------------------------------
    # 10. Kết luận / Demo (1 phút)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "08 · Kết luận", "Thông điệp: RL thuần chưa vượt rule; residual ổn định hơn", 10, "1 phút")
    add_footer(s, "1 phút")

    add_card(
        s,
        0.62,
        1.55,
        3.9,
        2.4,
        "RL thuần",
        [
            "PPO/SAC **chưa vượt rule**",
            f"SAC cao hơn rule **{vns(sac_gap, 1)}%** chi phí",
            "PPO phân tán; SAC ổn định hơn",
            "Chưa hội tụ rõ trong ngân sách này",
        ],
        ROSE,
        body_size=10.5,
    )
    add_card(
        s,
        4.72,
        1.55,
        3.9,
        2.4,
        "Residual / BC",
        [
            "Sát rule, ổn định qua seed",
            "Nhưng **thua rule 5/5 seed**",
            "Là biến thể **hậu kiểm**",
            "Không dùng để chọn mô hình",
        ],
        GREEN,
        body_size=10.5,
    )
    add_card(
        s,
        8.82,
        1.55,
        3.9,
        2.4,
        "Hướng tiếp",
        [
            "Rule prior + RL có kiểm soát",
            "Reward shaping + terminal value",
            "Dữ liệu tòa nhà Việt Nam",
            "Huấn luyện lại cho giá 2026",
        ],
        TEAL,
        body_size=10.5,
    )

    add_rect(s, 0.62, 4.3, 7.5, 2.15, WHITE, line=LINE, rounded=True)
    add_text(s, 0.82, 4.48, 7.1, 0.3, "Demo (nếu còn thời gian)", 11, True, TEAL_DARK)
    add_text(s, 0.82, 4.85, 7.1, 0.3, "Dashboard Streamlit: 6b07116c66226db3006ed3da.streamlit.app", 10, False, INK)
    add_text(s, 0.82, 5.22, 7.1, 0.9, "Xem kết quả 5 seed, robustness 2026, provenance và learning curve.\n"
             "Nếu hết giờ: bỏ demo, chốt bằng thông điệp bên phải.", 9, False, MUTED, line_spacing=1.3)
    add_rect(s, 8.35, 4.3, 4.37, 2.15, TEAL_DARK, rounded=True)
    add_text(s, 8.58, 4.48, 3.9, 0.28, "THÔNG ĐIỆP CHỐT", 9, True, RGBColor(153, 246, 228))
    add_text(s, 8.58, 4.82, 3.9, 1.1, "RL thuần chưa vượt rule.\nResidual ổn định hơn,\nnhưng vẫn là bài học về prior.", 15, True, WHITE, line_spacing=1.25)
    add_note(
        s,
        "Kết luận: RL thuần chưa vượt rule trong cấu hình này. SAC ổn định hơn PPO nhưng vẫn cao hơn rule khoảng 1,7% chi phí. "
        "Residual/BC sát rule và ổn định hơn, nhưng thua rule 5/5 seed và là phân tích hậu kiểm. "
        "Nếu còn thời gian, mở dashboard; nếu không, chốt bằng thông điệp: RL thuần chưa vượt rule, residual ổn định hơn nhưng vẫn là bài học về prior.",
    )

    # ------------------------------------------------------------------
    # 11. Backup — số liệu chi tiết
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, BG, rounded=False)
    add_header(s, "Backup", "Số liệu chính — dùng khi Q&A", 11, "dự phòng")
    add_footer(s, "dự phòng")

    rows = [["Tác tử", "adj_cost (×10⁸)", "Saving / LP", "Tự tiêu thụ", "Chu kỳ"]]
    for key, label, _, _ in ALGOS:
        d = metrics[key]
        rows.append(
            [
                label,
                f"{vn(d['adj_cost'].mean()/1e8, 3)} ± {vn(d['adj_cost'].std(ddof=1)/1e8, 3)}",
                f"{vn(d['saving_ratio_vs_LP'].mean(), 3)} ± {vn(d['saving_ratio_vs_LP'].std(ddof=1), 3)}",
                vn(d['self_consumption'].mean(), 3),
                f"{vn(d['cycles'].mean(), 1)} ± {vn(d['cycles'].std(ddof=1), 1)}",
            ]
        )
    add_table(
        s,
        rows,
        0.62,
        1.55,
        7.85,
        4.6,
        [1.85, 2.05, 1.85, 1.15, 1.3],
        font_size=9.2,
        highlight_rows=(2, 5),
        align=["l", "r", "r", "r", "r"],
    )
    add_card(
        s,
        8.75,
        1.55,
        3.9,
        1.55,
        "Baseline",
        [
            f"Không pin: **{vn(no_batt, 3)}**",
            f"Rule: **{vn(rule, 3)}** (0,882)",
            f"MPC: **{vn(mpc, 3)}** (0,794)",
            f"LP: **{vn(lp, 3)}** (1,000)",
        ],
        TEAL,
        body_size=9.5,
    )
    add_card(
        s,
        8.75,
        3.25,
        3.9,
        1.55,
        "Đọc bảng",
        [
            "SAC 150k bước; PPO 300k bước",
            "5 seed; mean ± std",
            "Residual/BC là hậu kiểm",
            "LP là cận dưới, không phải baseline",
        ],
        AMBER,
        body_size=9.5,
    )
    add_text(s, 8.75, 5.05, 3.9, 0.7, "Chi tiết: results/summary_tables.txt\nvà report/main.tex (Phần D).", 9, False, MUTED, line_spacing=1.3)
    add_rect(s, 0.62, 6.25, 12.1, 0.42, RGBColor(255, 247, 232), line=RGBColor(240, 210, 160), rounded=True)
    add_text(s, 0.78, 6.32, 11.8, 0.28, "Caveat: pv_hat oracle có nhiễu (upper bound) · train 9 gap>1h (469h) · custom PPO GAE truncation xấp xỉ · residual/BC hậu kiểm.", 8.2, True, RGBColor(140, 90, 20))
    add_note(
        s,
        "Slide dự phòng, chỉ mở nếu được hỏi số liệu chi tiết. Nhắc lại: LP oracle là cận dưới; "
        "residual/BC là hậu kiểm; SAC 150k bước, PPO 300k bước. Caveat: pv_hat oracle (upper bound), "
        "train có 9 gap>1h, custom PPO xấp xỉ GAE truncation giữa buffer.",
    )

    prs.save(OUT)
    print(f"Saved {OUT} ({len(prs.slides)} slides)")


def main() -> None:
    metrics = load_metrics()
    baselines = load_baselines()
    seed_fig = make_seed_figure(metrics, baselines)
    robustness_fig = make_robustness_figure()
    print(f"Saved {seed_fig}")
    print(f"Saved {robustness_fig}")
    build_deck(seed_fig, robustness_fig)


if __name__ == "__main__":
    main()
