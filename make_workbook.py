"""Build a multi-sheet Excel summary workbook from counts.csv and particles.csv.

Usage:
    python make_workbook.py <counts.csv> <particles.csv> <out.xlsx> [note] [fill_samples]
"""

import csv
import re
import sys

from openpyxl import Workbook
from openpyxl.chart import BarChart, PieChart, Reference
from openpyxl.chart.data_source import NumDataSource, NumRef
from openpyxl.chart.error_bar import ErrorBars
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

KINDS = [
    "1 alone",
    "2 touching or very close",
    "3 overlapping",
    "4 dim one hidden under a bright one",
    "5 small speck",
    "6 dim speck",
    "7 fibre",
]
SHORT = [
    "Alone",
    "Touching / very close",
    "Overlapping",
    "Dim one under bright one",
    "Small speck",
    "Dim speck",
    "Fibre",
]

FONT = "Arial"
HEAD = Font(name=FONT, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="2F5D50")
BODY = Font(name=FONT)
BOLD = Font(name=FONT, bold=True)
ITALIC_MUTED = Font(name=FONT, italic=True, color="555555")
THIN = Border(bottom=Side(style="thin", color="BBBBBB"))
ORANGE_FILL = PatternFill("solid", fgColor="FCE4D6")


def sample_key(name):
    m = re.match(r"^(v|\d+)\.?(\d+)", name, re.I)
    if not m:
        return (10 ** 6, name)
    grp = 999 if m.group(1).lower() == "v" else int(m.group(1))
    return (grp, int(m.group(2)))


def group_of(name):
    m = re.match(r"^(v|\d+)", name, re.I)
    if not m:
        return name
    return "v" if m.group(1).lower() == "v" else m.group(1)


def header(ws, row, names, widths=None):
    for col, label in enumerate(names, 1):
        cell = ws.cell(row=row, column=col, value=label)
        cell.font = HEAD
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    ws.row_dimensions[row].height = 32
    if widths:
        for col, width in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = ws.cell(row=row + 1, column=1)


def _style_bar_chart(chart, title, y_title, width, height, x_title=None, stacked=False, legend_pos=None):
    chart.type = "col"
    if stacked:
        chart.grouping = "stacked"
        chart.overlap = 100
    chart.title = title
    chart.y_axis.title = y_title
    if x_title:
        chart.x_axis.title = x_title
    chart.width = width
    chart.height = height
    chart.roundedCorners = False
    chart.title.overlay = False
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    if legend_pos is None:
        chart.legend = None
    else:
        chart.legend.position = legend_pos
        chart.legend.overlay = False


def _attach_sd_bars(series, ref_expr):
    src = NumDataSource(numRef=NumRef(f=ref_expr))
    series.errBars = ErrorBars(
        errDir="y", errBarType="both", errValType="cust", noEndCap=False, plus=src, minus=src
    )


def _load_counts(counts_csv):
    photos, skipped = [], []
    with open(counts_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["count"] in ("", None):
                skipped.append(row)
                continue
            sample = row["folder"].split("/")[0].split("\\")[0] or row["bottle"]
            cat_vals = [int(row[k] or 0) for k in KINDS]
            cat_vals[6] += int(row.get("glowing band") or 0)
            cat_vals[0] += int(row.get("not sorted") or 0)
            photos.append({
                "sample": sample,
                "image": row["image"].replace("\\", "/").split("/")[-1],
                "background": row["background"],
                "count": int(row["count"]),
                "kinds": cat_vals,
            })
    photos.sort(key=lambda p: (sample_key(p["sample"]), p["image"]))
    return photos, skipped


def main(counts_csv, particles_csv, out, note="", fill=""):
    photos, skipped = _load_counts(counts_csv)
    samples = sorted({p["sample"] for p in photos}, key=sample_key)
    groups = sorted({group_of(s) for s in samples}, key=lambda g: (g == "v", g))

    wb = Workbook()

    # Summary by sample
    ws = wb.active
    ws.title = "Summary by sample"
    ws["A1"] = "Microplastics per sample folder - Digital Microscope new sample 1L"
    ws["A1"].font = Font(name=FONT, bold=True, size=13)
    ws["A2"] = (
        "Counted locally by Microplastic Counter. Each particle maps to one of 7 categories; "
        "category columns sum to Total MPs via formulas referencing 'Per photo'."
    )
    ws["A2"].font = ITALIC_MUTED
    if note:
        ws["A3"] = note
        ws["A3"].font = Font(name=FONT, italic=True, color="9C2A00")

    cols = ["Sample", "Group", "Photos", "Total MPs", "Average per photo"] + SHORT
    header(ws, 4, cols, [11, 8, 9, 11, 11] + [12] * 7)

    last_photo_row = len(photos) + 1
    per_ref = "'Per photo'"
    for idx, sample in enumerate(samples):
        r = 5 + idx
        ws.cell(row=r, column=1, value=sample)
        ws.cell(row=r, column=2, value=group_of(sample))
        ws.cell(row=r, column=3, value=f"=COUNTIF({per_ref}!$A$2:$A${last_photo_row},A{r})")
        ws.cell(row=r, column=4, value=f"=SUMIF({per_ref}!$A$2:$A${last_photo_row},A{r},{per_ref}!$C$2:$C${last_photo_row})")
        avg_cell = ws.cell(row=r, column=5, value=f"=IF(C{r}=0,0,D{r}/C{r})")
        avg_cell.number_format = "0.0"
        for k in range(7):
            src_col = get_column_letter(4 + k)
            ws.cell(
                row=r,
                column=6 + k,
                value=f"=SUMIF({per_ref}!$A$2:$A${last_photo_row},A{r},{per_ref}!${src_col}$2:${src_col}${last_photo_row})",
            )
        for c in range(1, 13):
            ws.cell(row=r, column=c).font = BODY
            ws.cell(row=r, column=c).border = THIN

    total_row = 5 + len(samples)
    ws.cell(row=total_row, column=1, value="All samples").font = BOLD
    for c in range(3, 13):
        col_ltr = get_column_letter(c)
        cell = ws.cell(row=total_row, column=c)
        if c == 5:
            cell.value = f"=IF(C{total_row}=0,0,D{total_row}/C{total_row})"
            cell.number_format = "0.0"
        else:
            cell.value = f"=SUM({col_ltr}5:{col_ltr}{total_row - 1})"
        cell.font = BOLD

    share_row = total_row + 1
    ws.cell(row=share_row, column=1, value="Share of all MPs").font = Font(name=FONT, italic=True)
    for c in range(6, 13):
        col_ltr = get_column_letter(c)
        cell = ws.cell(row=share_row, column=c, value=f"=IF($D${total_row}=0,0,{col_ltr}{total_row}/$D${total_row})")
        cell.number_format = "0.0%"
        cell.font = Font(name=FONT, italic=True)

    stacked_bar = BarChart()
    _style_bar_chart(
        stacked_bar, "Microplastics per sample folder, by kind", "Microplastics counted",
        width=30, height=11, x_title="Sample folder", stacked=True, legend_pos="b",
    )
    stacked_bar.add_data(Reference(ws, min_col=6, max_col=12, min_row=4, max_row=total_row - 1), titles_from_data=True)
    stacked_bar.set_categories(Reference(ws, min_col=1, min_row=5, max_row=total_row - 1))
    ws.add_chart(stacked_bar, f"A{share_row + 3}")

    avg_bar = BarChart()
    _style_bar_chart(
        avg_bar, "Average microplastics per photo, by sample folder", "MPs per photo",
        width=30, height=9,
    )
    avg_bar.add_data(Reference(ws, min_col=5, min_row=4, max_row=total_row - 1), titles_from_data=True)
    avg_bar.set_categories(Reference(ws, min_col=1, min_row=5, max_row=total_row - 1))
    ws.add_chart(avg_bar, f"A{share_row + 26}")

    # Summary by group
    wg = wb.create_sheet("Summary by group")
    wg["A1"] = "Microplastics per sample group"
    wg["A1"].font = Font(name=FONT, bold=True, size=13)
    header(
        wg, 3,
        ["Group", "Sample folders", "Photos", "Total MPs", "Average per photo"] + SHORT,
        [9, 9, 9, 11, 11] + [12] * 7,
    )
    summ_ref = "'Summary by sample'"
    end_row = total_row - 1
    for idx, grp in enumerate(groups):
        r = 4 + idx
        wg.cell(row=r, column=1, value=grp)
        wg.cell(row=r, column=2, value=f"=COUNTIF({summ_ref}!$B$5:$B${end_row},A{r})")
        for col, src_ltr in ((3, "C"), (4, "D")):
            wg.cell(row=r, column=col, value=f"=SUMIF({summ_ref}!$B$5:$B${end_row},A{r},{summ_ref}!${src_ltr}$5:${src_ltr}${end_row})")
        wg.cell(row=r, column=5, value=f"=IF(C{r}=0,0,D{r}/C{r})").number_format = "0.0"
        for k in range(7):
            src_ltr = get_column_letter(6 + k)
            wg.cell(
                row=r,
                column=6 + k,
                value=f"=SUMIF({summ_ref}!$B$5:$B${end_row},A{r},{summ_ref}!${src_ltr}$5:${src_ltr}${end_row})",
            )
        for c in range(1, 13):
            wg.cell(row=r, column=c).font = BODY
            wg.cell(row=r, column=c).border = THIN

    g_last = 3 + len(groups)
    grp_bar = BarChart()
    _style_bar_chart(
        grp_bar, "Microplastics per group, by kind", "Microplastics counted",
        width=20, height=10, stacked=True, legend_pos="r",
    )
    grp_bar.add_data(Reference(wg, min_col=6, max_col=12, min_row=3, max_row=g_last), titles_from_data=True)
    grp_bar.set_categories(Reference(wg, min_col=1, min_row=4, max_row=g_last))
    wg.add_chart(grp_bar, f"A{g_last + 3}")

    pie = PieChart()
    pie.title = "Share of each kind (all samples)"
    pie.add_data(Reference(ws, min_col=6, max_col=12, min_row=total_row, max_row=total_row), from_rows=True)
    pie.set_categories(Reference(ws, min_col=6, max_col=12, min_row=4, max_row=4))
    pie.dataLabels = DataLabelList()
    pie.dataLabels.showPercent = True
    pie.height = 10
    pie.width = 14
    pie.roundedCorners = False
    pie.legend.overlay = False
    pie.title.overlay = False
    wg.add_chart(pie, f"N{g_last + 3}")

    # By variant
    fill_samples = sorted({f.strip() for f in fill.split(",") if f.strip()} - set(samples), key=sample_key)
    wv = wb.create_sheet("By variant", 2)
    wv["A1"] = "Microplastics per variant"
    wv["A1"].font = Font(name=FONT, bold=True, size=13)
    wv["A2"] = (
        "Sample values are mean MPs per photo. Missing samples are imputed with their variant mean (highlighted orange)."
    )
    wv["A2"].font = ITALIC_MUTED

    groups_all = sorted({group_of(s) for s in samples + fill_samples}, key=lambda g: (g == "v", g))
    vt = 5
    header(
        wv,
        vt - 1,
        [
            "Variant", "Samples counted", "Samples filled with mean", "Mean MPs per photo",
            "SD between samples", "SE", "Photos counted", "MPs counted",
        ]
        + ["Mean per photo: " + k for k in SHORT],
        [9, 10, 12, 12, 11, 9, 10, 10] + [12] * 7,
    )
    wv.freeze_panes = None

    st = vt + len(groups_all) + 3
    all_rows = sorted(
        [(s, "counted") for s in samples] + [(s, "no photos - variant mean used") for s in fill_samples],
        key=lambda item: sample_key(item[0]),
    )
    first_s, last_s = st + 1, st + len(all_rows)
    rng_a = f"$A${first_s}:$A${last_s}"
    rng_d = f"$D${first_s}:$D${last_s}"
    rng_e = f"$E${first_s}:$E${last_s}"

    for idx, grp in enumerate(groups_all):
        r = vt + idx
        wv.cell(row=r, column=1, value=grp)
        wv.cell(row=r, column=2, value=f'=COUNTIFS({rng_a},A{r},{rng_e},"counted")')
        wv.cell(row=r, column=3, value=f'=COUNTIFS({rng_a},A{r},{rng_e},"<>counted")')
        wv.cell(row=r, column=4, value=f"=AVERAGEIF({rng_a},A{r},{rng_d})").number_format = "0.00"
        wv.cell(
            row=r, column=5,
            value=f"=IF(B{r}+C{r}<2,0,SQRT(SUMPRODUCT(({rng_a}=A{r})*({rng_d}-D{r})^2)/(B{r}+C{r}-1)))",
        ).number_format = "0.00"
        wv.cell(row=r, column=6, value=f"=IF(B{r}+C{r}=0,0,E{r}/SQRT(B{r}+C{r}))").number_format = "0.00"
        wv.cell(row=r, column=7, value=f"=SUMIF({summ_ref}!$B$5:$B${end_row},A{r},{summ_ref}!$C$5:$C${end_row})")
        wv.cell(row=r, column=8, value=f"=SUMIF({summ_ref}!$B$5:$B${end_row},A{r},{summ_ref}!$D$5:$D${end_row})")
        for k in range(7):
            src_ltr = get_column_letter(6 + k)
            wv.cell(
                row=r, column=9 + k,
                value=f"=IF(G{r}=0,0,SUMIF({summ_ref}!$B$5:$B${end_row},A{r},{summ_ref}!${src_ltr}$5:${src_ltr}${end_row})/G{r})",
            ).number_format = "0.00"
        for c in range(1, 16):
            wv.cell(row=r, column=c).font = BODY
            wv.cell(row=r, column=c).border = THIN

    v_last = vt + len(groups_all) - 1
    for col, title in enumerate(["Variant", "Sample", "Photos", "Avg MPs per photo", "Source"], 1):
        cell = wv.cell(row=st, column=col, value=title)
        cell.font = HEAD
        cell.fill = HEAD_FILL

    sample_row_map = {s: 5 + i for i, s in enumerate(samples)}
    for idx, (s_name, src_flag) in enumerate(all_rows):
        r = first_s + idx
        wv.cell(row=r, column=1, value=group_of(s_name))
        wv.cell(row=r, column=2, value=s_name)
        wv.cell(row=r, column=5, value=src_flag)
        if src_flag == "counted":
            wv.cell(row=r, column=3, value=f"={summ_ref}!C{sample_row_map[s_name]}")
            wv.cell(row=r, column=4, value=f"={summ_ref}!E{sample_row_map[s_name]}")
        else:
            wv.cell(row=r, column=3, value=0)
            wv.cell(row=r, column=4, value=f'=AVERAGEIFS({rng_d},{rng_a},A{r},{rng_e},"counted")')
            for c in range(1, 6):
                wv.cell(row=r, column=c).fill = ORANGE_FILL
        wv.cell(row=r, column=4).number_format = "0.00"
        for c in range(1, 6):
            wv.cell(row=r, column=c).font = BODY
            wv.cell(row=r, column=c).border = THIN

    vchart = BarChart()
    _style_bar_chart(
        vchart, "Mean microplastics per photo by variant (error bars: SD between samples)",
        "MPs per photo", width=18, height=10, x_title="Variant",
    )
    vchart.add_data(Reference(wv, min_col=4, min_row=vt - 1, max_row=v_last), titles_from_data=True)
    vchart.set_categories(Reference(wv, min_col=1, min_row=vt, max_row=v_last))
    _attach_sd_bars(vchart.series[0], f"'By variant'!$E${vt}:$E${v_last}")
    wv.add_chart(vchart, "Q4")

    kchart = BarChart()
    _style_bar_chart(
        kchart, "Mean microplastics per photo by variant, split into the 7 kinds",
        "MPs per photo", width=18, height=10, stacked=True, legend_pos="r",
    )
    kchart.add_data(Reference(wv, min_col=9, max_col=15, min_row=vt - 1, max_row=v_last), titles_from_data=True)
    kchart.set_categories(Reference(wv, min_col=1, min_row=vt, max_row=v_last))
    wv.add_chart(kchart, "AC4")

    schart = BarChart()
    _style_bar_chart(
        schart, "Average microplastics per photo in every sample (filled samples = variant mean)",
        "MPs per photo", width=34, height=10,
    )
    schart.add_data(Reference(wv, min_col=4, min_row=st, max_row=last_s), titles_from_data=True)
    schart.set_categories(Reference(wv, min_col=2, min_row=first_s, max_row=last_s))
    wv.add_chart(schart, f"G{max(st, 27)}")

    # Per litre
    wl = wb.create_sheet("Per litre", 0)
    wl["A1"] = "Microplastics per litre of water"
    wl["A1"].font = Font(name=FONT, bold=True, size=13)
    wl["A2"] = (
        "Each sample represents one filter. MPs/L = total MPs counted on filter / filtered volume (L). "
        "Samples without full-size photos use their variant mean (orange)."
    )
    wl["A2"].font = ITALIC_MUTED
    wl["A3"] = "Water filtered per filter paper (litres):"
    wl["A3"].font = BOLD

    vol_cell = wl["E3"]
    vol_cell.value = 0.5
    vol_cell.font = Font(name=FONT, color="0000FF", bold=True)
    vol_cell.fill = PatternFill("solid", fgColor="FFFF00")
    vol_cell.number_format = "0.00"
    wl["F3"] = "Input: edit if a filter processed a different volume."
    wl["F3"].font = ITALIC_MUTED

    lt = 6
    header(
        wl, lt,
        [
            "Variant", "Samples counted", "Samples filled with mean", "Mean MPs per litre",
            "SD between samples", "SE", "Lowest sample (MPs/L)", "Highest sample (MPs/L)",
        ],
        [9, 10, 12, 14, 12, 10, 13, 13],
    )
    wl.freeze_panes = None

    ls = lt + len(groups_all) + 3
    lfirst, llast = ls + 1, ls + len(all_rows)
    la = f"$A${lfirst}:$A${llast}"
    le = f"$E${lfirst}:$E${llast}"
    lf = f"$F${lfirst}:$F${llast}"

    for idx, grp in enumerate(groups_all):
        r = lt + 1 + idx
        wl.cell(row=r, column=1, value=grp)
        wl.cell(row=r, column=2, value=f'=COUNTIFS({la},A{r},{lf},"counted")')
        wl.cell(row=r, column=3, value=f'=COUNTIFS({la},A{r},{lf},"<>counted")')
        wl.cell(row=r, column=4, value=f"=AVERAGEIF({la},A{r},{le})").number_format = "#,##0"
        wl.cell(
            row=r, column=5,
            value=f"=IF(B{r}+C{r}<2,0,SQRT(SUMPRODUCT(({la}=A{r})*({le}-D{r})^2)/(B{r}+C{r}-1)))",
        ).number_format = "#,##0"
        wl.cell(row=r, column=6, value=f"=IF(B{r}+C{r}=0,0,E{r}/SQRT(B{r}+C{r}))").number_format = "#,##0"
        wl.cell(row=r, column=7, value=f'=_xlfn.MINIFS({le},{la},A{r},{lf},"counted")').number_format = "#,##0"
        wl.cell(row=r, column=8, value=f'=_xlfn.MAXIFS({le},{la},A{r},{lf},"counted")').number_format = "#,##0"
        for c in range(1, 9):
            wl.cell(row=r, column=c).font = BODY
            wl.cell(row=r, column=c).border = THIN

    l_last = lt + len(groups_all)
    for col, title in enumerate(["Variant", "Sample", "Photos", "MPs counted on the filter", "MPs per litre", "Source"], 1):
        cell = wl.cell(row=ls, column=col, value=title)
        cell.font = HEAD
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    wl.row_dimensions[ls].height = 32

    for idx, (s_name, src_flag) in enumerate(all_rows):
        r = lfirst + idx
        wl.cell(row=r, column=1, value=group_of(s_name))
        wl.cell(row=r, column=2, value=s_name)
        wl.cell(row=r, column=6, value=src_flag)
        if src_flag == "counted":
            wl.cell(row=r, column=3, value=f"={summ_ref}!C{sample_row_map[s_name]}")
            wl.cell(row=r, column=4, value=f"={summ_ref}!D{sample_row_map[s_name]}")
            wl.cell(row=r, column=5, value=f"=IF($E$3=0,0,D{r}/$E$3)")
        else:
            wl.cell(row=r, column=3, value=0)
            wl.cell(row=r, column=4, value=0)
            wl.cell(row=r, column=5, value=f'=AVERAGEIFS({le},{la},A{r},{lf},"counted")')
            for c in range(1, 7):
                wl.cell(row=r, column=c).fill = ORANGE_FILL
        wl.cell(row=r, column=4).number_format = "#,##0"
        wl.cell(row=r, column=5).number_format = "#,##0"
        for c in range(1, 7):
            wl.cell(row=r, column=c).font = BODY
            wl.cell(row=r, column=c).border = THIN

    lchart = BarChart()
    _style_bar_chart(
        lchart, "Mean microplastics per litre by variant (error bars: SD between samples)",
        "MPs per litre", width=18, height=10, x_title="Variant",
    )
    lchart.add_data(Reference(wl, min_col=4, min_row=lt, max_row=l_last), titles_from_data=True)
    lchart.set_categories(Reference(wl, min_col=1, min_row=lt + 1, max_row=l_last))
    _attach_sd_bars(lchart.series[0], f"'Per litre'!$E${lt + 1}:$E${l_last}")
    lchart.series[0].dLbls = DataLabelList()
    lchart.series[0].dLbls.showVal = True
    lchart.series[0].dLbls.numFmt = "#,##0"
    wl.add_chart(lchart, "J3")

    pchart = BarChart()
    _style_bar_chart(
        pchart, "Microplastics per litre in every sample (filled samples = variant mean)",
        "MPs per litre", width=34, height=10,
    )
    pchart.add_data(Reference(wl, min_col=5, min_row=ls, max_row=llast), titles_from_data=True)
    pchart.set_categories(Reference(wl, min_col=2, min_row=lfirst, max_row=llast))
    wl.add_chart(pchart, f"H{ls}")

    # Per photo
    wp = wb.create_sheet("Per photo")
    header(wp, 1, ["Sample", "Photo", "Total MPs"] + SHORT + ["Background"], [9, 30, 10] + [12] * 7 + [12])
    for r, p in enumerate(photos, 2):
        vals = [p["sample"], p["image"], p["count"]] + p["kinds"] + [p["background"]]
        for c, val in enumerate(vals, 1):
            wp.cell(row=r, column=c, value=val).font = BODY
    wp.auto_filter.ref = f"A1:K{len(photos) + 1}"

    # Per particle
    wq = wb.create_sheet("Per particle")
    header(
        wq, 1,
        ["Sample", "Photo", "x (pixel)", "y (pixel)", "Circle radius (pixels)", "Kind number", "Kind"],
        [9, 30, 9, 9, 11, 8, 30],
    )
    with open(particles_csv, newline="") as fh:
        p_rows = list(csv.DictReader(fh))
    p_rows.sort(key=lambda r: (sample_key(r["folder"].split("/")[0].split("\\")[0]), r["image"]))

    row_idx = 1
    for row in p_rows:
        row_idx += 1
        sample = row["folder"].split("/")[0].split("\\")[0]
        kind_no = int(row["kind number"]) if row["kind number"] not in ("", None) else None
        if row["kind"] == "glowing band":
            kind_no = 7
        elif not kind_no:
            kind_no = 1
        vals = [
            sample,
            row["image"].replace("\\", "/").split("/")[-1],
            round(float(row["x"]), 1),
            round(float(row["y"]), 1),
            int(float(row["radius"])),
            kind_no,
            SHORT[kind_no - 1],
        ]
        for c, val in enumerate(vals, 1):
            wq.cell(row=row_idx, column=c, value=val)
    wq.auto_filter.ref = f"A1:G{row_idx}"

    # Category legend
    wk = wb.create_sheet("The 7 kinds")
    header(wk, 1, ["Kind", "Name", "What it means"], [7, 28, 90])
    descriptions = [
        "Isolated particle surrounded by clear filter background.",
        "Touching or closely spaced particles separated by an intensity valley between peaks.",
        "Overlapping particles separated by a contour waist or opposing notches.",
        "Dim particle partially occluded by a brighter neighbour, detected as a lower-intensity shelf.",
        "Small particle with area below 60 pixels.",
        "Faint particle with peak rise below 15 intensity units above background.",
        "Elongated fibre or continuous glowing line counted as a single object.",
    ]
    for idx, (lbl, desc) in enumerate(zip(SHORT, descriptions), 2):
        for c, val in enumerate([idx - 1, lbl, desc], 1):
            cell = wk.cell(row=idx, column=c, value=val)
            cell.font = BODY
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    footer_row = len(descriptions) + 3
    wk.cell(
        row=footer_row,
        column=1,
        value="Priority order: fibre/line -> touching/overlapping/hidden -> dim speck -> small speck -> alone.",
    ).font = Font(name=FONT, italic=True)
    if skipped:
        wk.cell(
            row=footer_row + 1,
            column=1,
            value=f"{len(skipped)} photo(s) could not be counted; see counts.csv.",
        ).font = Font(name=FONT, italic=True)

    wb.save(out)
    print(f"Wrote {len(photos)} photos, {len(samples)} samples, {row_idx - 1} particles -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
