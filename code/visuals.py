"""Рисунки для Jupyter и экспортные версии по правилам DESIGNE/DESIGN_CODE.md."""
from io import BytesIO

import numpy as np
from IPython.display import display, Image
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from DESIGNE import dano_charts as dc
from study import ROOT

SAVE = False


def num(x, n=0, signed=False):
    return format(x, f"{'+' if signed else ''},.{n}f").replace(",", " ").replace(".", ",").replace("-", "−")


def pct(x, n=1):
    return num(x, n) + "%"


def gap(x):
    return num(x, 2, True)


def prob(p):
    return "< 0,001" if p < .001 else num(p, 4)


def show(fig, name):
    """Фиксированный размер превью, те же поля при экспорте."""
    try:
        if SAVE:
            dc.export(fig, ROOT / "code" / "exports" / name)
        out = BytesIO()
        with dc.theme(), dc.mpl.rc_context({"savefig.bbox": None}):
            fig.savefig(out, format="png", dpi=108, facecolor="white")
        display(Image(data=out.getvalue(), width=round(fig.get_figwidth() * 72)))
    finally:
        plt.close(fig)


def table(name, headers, rows, focus=(), left=(0,), size=20):
    """Ширина колонок зависит от текста с учётом метрик шрифта T-Sans."""
    data = [[str(x) for x in row] for row in [headers, *rows]]
    assert all(len(row) == len(headers) for row in data)
    with dc.theme():
        fig = plt.figure(figsize=(16, 5), dpi=72)
        renderer = fig.canvas.get_renderer()
        def weight(i):
            return "Medium" if i == 0 or i-1 in focus else "Regular"
        def widths(s):
            return np.array([max(renderer.get_text_width_height_descent(
                line, dc.font(s, weight(i)), False)[0]
                for i, row in enumerate(data) for line in row[j].splitlines())
                for j in range(len(headers))])
        w = widths(size)
        while w.sum() + len(w)*24 > 1152:
            size -= 1
            if size < 15:
                raise ValueError(f"Разбейте слишком широкую таблицу {name}")
            w = widths(size)
        span = np.maximum(24, (1152-w.sum())/len(w))
        widths_px = w + span
        heights = [max(cell.count("\n")+1 for cell in row)*(size+6)+24 for row in data]
        h = sum(heights)+4
        fig.set_size_inches(16, h/72)
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1152), ylim=(h, 0))
        ax.axis("off")
        y = 0
        for i, (row, height) in enumerate(zip(data, heights)):
            if i-1 in focus:
                ax.axhspan(y, y+height, color=dc.LIGHT, lw=0, zorder=0)
            x = 0
            for j, (s, width) in enumerate(zip(row, widths_px)):
                ax.text(x + (12 if j in left else width-12), y+height/2, s,
                        ha="left" if j in left else "right", va="center",
                        fontproperties=dc.font(size, weight(i)))
                x += width
            y += height
            ax.axhline(y, color=dc.INK if i == 0 else dc.RULE, lw=3 if i == 0 else 1)
        show(fig, name)


def intervals(name, labels, values, unit="Разница, п. п.", digits=2, xlim=None, header="Группа"):
    """Строка values содержит оценку и обе границы 95%-го ДИ."""
    v, lo, hi = np.array(values).T
    assert len(labels) == len(v) and np.all(lo <= v) and np.all(v <= hi)
    with dc.theme():
        h = max(300, len(v)*54+124)
        fig, ax = dc._plot((1152, h), 340, 60, 350, 60)
        ax.grid(False)
        ax.xaxis.grid(True)
        ax.spines.bottom.set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))
        ax.set_ylim(len(v)-.5, -.5)
        ax.set_yticks([])
        ax.axvline(0, color=dc.INK, lw=1.2)
        ax.errorbar(v, range(len(v)), xerr=[v-lo, hi-v], fmt="o", ms=15, capsize=6,
                    color=dc.INK, mfc=dc.YELLOW, mew=1.6, lw=3)
        if xlim is not None:
            ax.set_xlim(xlim)
            ax.set_xticks(np.arange(0, xlim[1]+1, 10))
        for i, label in enumerate(labels):
            for x, s, align in [(10, label, "left"), (908, num(v[i], digits, True), "right"),
                                (1138, f"[{num(lo[i],digits)} … {num(hi[i],digits)}]", "right")]:
                ax.text((x-340)/462, i, s, transform=ax.get_yaxis_transform(),
                        va="center", ha=align, fontproperties=dc.font(20, "Medium" if x==908 else "Regular"))
        for x, s, align in [(10, header, "left"), (340, unit, "left"), (908, "Оценка", "right"),
                            (1138, "95% ДИ", "right")]:
            fig.text(x/1152, 1-28/h, s, va="center", ha=align, fontproperties=dc.font(20,"Medium"))
        show(fig, name)


def paired(name, labels, a, b, legend, unit, limit=100):
    fig = dc.distribution(labels, list(a), list(b), ru=True)
    for t, label in zip(fig.texts, [*legend, unit]):
        t.set_text(label)
    fig.texts[1].set_x(.365)
    fig.artists[1].set_x(.332)
    ax = fig.axes[0]
    ax.set_yticks(np.linspace(0, limit, 5))
    ax.set_ylim(0, limit)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    show(fig, name)
