"""DANO charts for the payroll study. Measurements use a 1280 × 720 slide.
Imports have no effect on other plots. Run this file to rebuild the Russian assets.
"""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as Curve
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.ticker import FuncFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GREY, YELLOW, GOLD = "#333333", "#6C6C6C", "#FFDD2D", "#FFCB2C"
LIGHT, RULE, GRID = "#FFEE96", "#E1E1E1", "#EBEBEB"
TICK = 20
STROKE = TICK * .055
SPLIT, WIDE = (760, 376), (1152, 376)


@lru_cache(maxsize=1)
def _fonts():
    # Keep temporary TTFs alive while Matplotlib is using them.
    temp = TemporaryDirectory(prefix="dano-type-")
    files = {}
    with ZipFile(HERE / "Fonts.zip") as archive:
        for weight in ("Regular", "Medium", "Bold"):
            name = f"T-Sans_{weight}.ttf"
            path = Path(temp.name) / name
            path.write_bytes(archive.read("Fonts/T-Sans/T-Sans_2026_TTF/" + name))
            fontManager.addfont(path)
            files[weight] = str(path)
    return temp, files


def font(size=TICK, weight="Regular"):
    return FontProperties(fname=_fonts()[1][weight], size=size)


def theme():
    """Use with 'with theme():' around custom Matplotlib or Seaborn plots."""
    return mpl.rc_context({
        "font.family": [font().get_name()], "font.size": TICK,
        "text.color": INK, "axes.labelcolor": INK, "axes.titleweight": 500,
        "axes.titlesize": 24, "axes.labelsize": TICK,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 10, "ytick.major.pad": 10,
        "axes.edgecolor": INK, "axes.linewidth": STROKE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.spines.bottom": True, "axes.axisbelow": True, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": INK, "grid.alpha": .1,
        "grid.linewidth": STROKE, "grid.linestyle": "-",
        "lines.linewidth": 3 * STROKE, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=[GREY, YELLOW]),
        "axes.facecolor": "white", "figure.facecolor": "white", "figure.dpi": 72,
        "figure.figsize": [v / 72 for v in SPLIT],
        "svg.fonttype": "path", "pdf.fonttype": 42, "text.usetex": False,
    })


def export(fig, destination):
    """Preserve the designed margins. Use the SVG or a 3× PNG in slides."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with theme(), mpl.rc_context({"savefig.bbox": None}):
        for ext in (".svg", ".png"):
            fig.savefig(path.with_suffix(ext), dpi=216, facecolor="white", transparent=False)


def _plot(size, left, bottom, right, top):
    w, h = size
    fig = plt.figure(figsize=(w/72, h/72), dpi=72)
    ax = fig.add_axes([left/w, bottom/h, 1-(left+right)/w, 1-(bottom+top)/h])
    return fig, ax


def _number(value, ru, digits=1, signed=False):
    return format(value, f"{'+' if signed else ''}.{digits}f").replace(".", "," if ru else ".").replace("-", "−")


def _bar(ax, x, height, width, color, gradient=False):
    """Vertical positive bar. Round the two free corners in display units."""
    if height == 0:
        return
    a, b = x - width/2, x + width/2
    sx, sy = ax.transData.get_matrix().diagonal()[:2]
    r = min(.12 * width * sx, height * sy / 2)
    dx, dy = r/sx, r/sy
    path = Curve([(a,0), (a,height-dy), (a,height), (a+dx,height),
                  (b-dx,height), (b,height), (b,height-dy), (b,0), (a,0)],
                 [1,2,3,3,2,3,3,2,79])
    patch = PathPatch(path, facecolor="none" if gradient else color, edgecolor="none", zorder=2)
    ax.add_patch(patch)
    if gradient:
        im = ax.imshow(np.linspace(0,1,512)[:,None], origin="lower", aspect="auto",
                       extent=(a,b,0,height), zorder=2, interpolation="bilinear",
                       cmap=LinearSegmentedColormap.from_list("focus", [GOLD,YELLOW]))
        im.set_clip_path(patch)


def shares(labels, values, *, ru=False, digits=2):
    """Two percentage values in 0..100 units, reference first and focus second."""
    if len(labels) != 2 or len(values) != 2 or not all(0 <= v <= 100 for v in values):
        raise ValueError("Provide two labels and two percentages between 0 and 100.")
    with theme():
        fig, ax = _plot(SPLIT, 72, 54, 18, 39)
        ax.set(xlim=(-.5, 1.5), ylim=(0, 100))
        ax.set_xticks([0,1], labels)
        ax.set_yticks(range(0,101,25))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        for i,v in enumerate(values):
            _bar(ax, i, v, .54, [GREY, YELLOW][i], gradient=i == 1)
            ax.annotate(_number(v, ru, digits)+"%", (i,v), (0,7), textcoords="offset points",
                        ha="center", va="bottom", fontproperties=font(24))
        return fig


def distribution(labels, before, after, *, ru=False):
    """Two distributions over the same ordered set of spending bands."""
    if len(labels) != len(before) or len(labels) != len(after) or not 1 <= len(labels) <= 6:
        raise ValueError("Use one to six aligned pairs.")
    if not all(0 <= v <= 100 for v in [*before, *after]):
        raise ValueError("Expected percentages.")
    with theme():
        fig, ax = _plot(WIDE, 68, 51, 15, 70)
        ymax = max(10, np.ceil(max(*before,*after)/10)*10)
        ax.set(xlim=(-.5, len(labels)-.5), ylim=(0,ymax))
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(np.arange(0,ymax+1, 10 if ymax<=50 else 20))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        for i,(values,name,color) in enumerate(zip((before,after),
                ("До","После") if ru else ("Before","After"), (GREY,YELLOW))):
            for j,v in enumerate(values):
                x = j + (i-.5)*.37
                _bar(ax, x, v, .33, color)
                ax.annotate(_number(v,ru)+"%", (x,v), (0,5), textcoords="offset points",
                            ha="center", va="bottom", fontproperties=font(20))
            fig.text(.10+i*.18, .948, name, va="center", fontproperties=font())
            fig.add_artist(FancyBboxPatch((.067+i*.18,.924),18/WIDE[0],18/WIDE[1],
                boxstyle="round,pad=0,rounding_size=3.6", mutation_scale=1/WIDE[0],
                mutation_aspect=WIDE[0]/WIDE[1], transform=fig.transFigure, fc=color, ec="none"))
        fig.text(.985, .948, "Расходы за три месяца, тыс." if ru else "Three-month spending, thousands",
                 ha="right", va="center", fontproperties=font(20, "Medium"))
        return fig


def matrix(values, *, ru=False):
    """Rows are initial spend, columns are initial sessions. Positive gaps in pp."""
    values = np.asarray(values)
    if values.shape != (3,3) or not np.all((0 <= values) & (values <= 40)):
        raise ValueError("Use a signed scale for negatives or expand the common 0–40 pp domain.")
    with theme():
        fig, ax = _plot(SPLIT, 162, 46, 10, 74)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        scale = LinearSegmentedColormap.from_list("gap", ["#F5F5F6", LIGHT, YELLOW])
        ax.imshow(values, vmin=0, vmax=40, cmap=scale, aspect="auto", interpolation="nearest")
        ticks = ["Низкие","Средние","Высокие"] if ru else ["Low","Middle","High"]
        ax.set_xticks(range(3), ["Мало","Средне","Много"] if ru else ticks)
        ax.xaxis.tick_top()
        ax.set_yticks(range(3),ticks)
        for pos in (.5,1.5):
            ax.axvline(pos, color="white", lw=5)
            ax.axhline(pos, color="white", lw=5)
        for (r,c), v in np.ndenumerate(values):
            ax.text(c,r,_number(v,ru,2,True),ha="center",va="center",fontproperties=font(25,"Medium"))
        for x,t in zip((.025,.605), ("Расходы до","Сессии до") if ru else ("Prior spend","Prior sessions")):
            fig.text(x,.944,t,ha="left" if x<.5 else "center",fontproperties=font(20,"Medium"))
        fig.text(.212,.025, "Разрыв, п. п.    0" if ru else "Gap in pp    0",fontproperties=font(18))
        key = fig.add_axes([.445,.029,.42,.032])
        key.imshow(np.arange(256)[None,:],aspect="auto",cmap=scale)
        key.axis("off")
        fig.text(.88,.025,"40",fontproperties=font(18))
        return fig


def intervals(labels, estimates, low, high, *, ru=False):
    """Two status groups, common weights. The zero line marks equal shares."""
    if not len(labels) == len(estimates) == len(low) == len(high) == 2:
        raise ValueError("Provide two status groups with two complete intervals.")
    if not all(l <= v <= h for l,v,h in zip(low,estimates,high)):
        raise ValueError("Each confidence interval must contain its estimate.")
    with theme():
        fig, ax = _plot(WIDE, 264, 65, 310, 64)
        ax.grid(False)
        ax.xaxis.grid(True)
        ax.spines.bottom.set_visible(False)
        xmin = min(-5, np.floor(min(low)/5)*5)
        xmax = max(5, np.ceil(max(high)/5)*5)
        ax.set(xlim=(xmin,xmax),ylim=(-.5,1.5))
        ax.set_xticks(np.arange(xmin,xmax+1,5))
        ax.set_yticks([1,0],labels)
        ax.axvline(0,color=INK,lw=STROKE)
        for y,v,l,h in zip([1,0],estimates,low,high):
            ax.hlines(y,l,h,lw=4,color=INK,zorder=3)
            ax.vlines([l,h],y-.06,y+.06,color=INK,lw=2)
            ax.plot(v,y,"o",ms=16,mec=INK,mew=1.6,mfc=YELLOW,zorder=4)
            ax.text(1.05,y,_number(v,ru,2,True),transform=ax.get_yaxis_transform(),
                    va="center",fontproperties=font(22,"Medium"))
            ax.text(1.22,y,f"[{_number(l,ru,2)}; {_number(h,ru,2)}]",
                    transform=ax.get_yaxis_transform(),va="center",fontproperties=font(20))
        headers = ("Зарплатный статус","Разрыв, п. п.","Оценка","95% ДИ") if ru else (
                   "Payroll status","Gap in pp","Estimate","95% CI")
        for x,s in zip((.026,.23,.756,.842),headers):
            fig.text(x,.907,s,fontproperties=font(20,"Medium"))
        return fig


def build(results, output, *, ru=True):
    """Rebuild the five examples from aggregate CSV files only."""
    import pandas as pd
    results = Path(results)
    read = lambda name: pd.read_csv(results / (name+".csv"), index_col=0)
    grid = read("grid").set_index("Сессии",append=True).sort_index()
    weights = grid[["N · Без продукта","N · С продуктом"]].sum(axis=1)
    rates = np.average(grid[["Без продукта, %","С продуктом, %"]],axis=0,weights=weights)
    gaps = grid["Разница, п. п."].unstack().to_numpy()
    dist = read("distribution")
    ci = read("comparison").loc[["Потеряли","Сохранили"]]
    groups = ["Без продукта","С продуктом"] if ru else ["Without product","With product"]
    status = ["Потеряли статус","Сохранили статус"] if ru else ["Lost payroll status","Kept payroll status"]
    counts = read("scenarios").loc[["Без продукта", "С продуктом"]]
    raw = 100 * counts["Оба"] / counts.sum(axis=1)
    figures = {
        "raw_shares": shares(groups,raw.to_numpy(),ru=ru),
        "weighted_shares": shares(groups,rates,ru=ru),
        "spending_bands": distribution(dist.index,dist["До"],dist["После"],ru=ru),
        "nine_groups": matrix(gaps,ru=ru),
        "status_gaps": intervals(status,*ci.to_numpy().T,ru=ru),
    }
    for name,fig in figures.items():
        export(fig, Path(output) / name)
        plt.close(fig)


if __name__ == "__main__":
    build(HERE.parent / "Фанаты Иркутска — 15 декабря" / "results", HERE / "charts")
