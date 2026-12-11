"""Accuracy, tuning budgets, losses, and the two numerical presentation charts."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

MODELS = {"softmax": "Softmax", "mlp_small": "Small MLP", "mlp_large": "Large MLP",
          "cnn_small": "Small CNN", "cnn_large": "Large CNN"}
# Colors, markers, and dashes make the four methods identifiable in print.
METHODS = {"sgd": ("SGD", "#526172", "s", ":"),
           "momentum": ("Momentum SGD", "#AB5018", "^", "--"),
           "adam": ("Adam", "#2C63A1", "o", "-."),
           "adamw": ("AdamW", "#007A6C", "D", "-")}
SEEDS = (1171, 1172, 1173)
TRAIN_COLOR, VAL_COLOR = "#A85522", "#106D73"
INK, GRID = "#172D3A", "#D8DEE1"
PDF_META = {"Creator": "MATH 300 project, plot_final_v2.py", "CreationDate": None, "ModDate": None}
PNG_META = {"Software": "MATH 300 project, plot_final_v2.py"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 15, "axes.titleweight": "semibold",
        "axes.edgecolor": "#AAB7BC", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 13, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
        "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "legend.fontsize": 12,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "pdf.use14corefonts": False, "savefig.facecolor": "white"})


def method_handles(lines):
    return [Line2D([], [], color=c, linestyle=ls if lines else "None", marker=mk, markersize=7,
                   linewidth=2.1, label=label, markerfacecolor="white", markeredgewidth=1.7)
            for label, c, mk, ls in METHODS.values()]


def test_figure(test):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.123, right=.979, bottom=.19, top=.80, wspace=.09)
    offsets = (-.255, -.085, .085, .255)
    for ax, budget, title in zip(axes, (1, 5), ("One learning rate", "Best of five rates")):
        for i in (0, 2, 4):
            ax.axhspan(i-.48, i+.48, color="#F0F4F4", zorder=0, linewidth=0)
        for offset, (method, (_, color, marker, _)) in zip(offsets, METHODS.items()):
            means, deviations = zip(*(test[m, method, budget] for m in MODELS))
            ax.errorbar(means, [i+offset for i in range(5)], xerr=deviations, fmt=marker,
                        color=color, ecolor=color, markersize=5.9, capsize=2.6, elinewidth=1.65,
                        markerfacecolor="white", markeredgewidth=1.35, zorder=2)
        ax.set_title(title, pad=8)
        ax.set_xlim(82, 93)
        ax.set_xticks([82, 84, 86, 88, 90, 92])
        ax.set_ylim(4.5, -.5)
        ax.set_yticks(range(5), list(MODELS.values()))
        ax.tick_params(axis="y", length=0, pad=7)
        ax.grid(axis="x", color=GRID, linewidth=.7)
        ax.spines["left"].set_visible(False)
    require(all(82 <= m-sd and m+sd <= 93 for m, sd in test.values()), "Test axis clips values")
    fig.legend(handles=method_handles(False), loc="upper center", ncol=4,
               bbox_to_anchor=(.53, 1.005), columnspacing=2, handletextpad=.3)
    fig.supxlabel("Official test accuracy (%)", x=.55, y=.076, fontsize=14)
    fig.text(.55, .02, "Points show means. Bars show one sample SD across three matched seeds.",
             ha="center", fontsize=11, color="#4E626A")
    return fig


def grid5(shared_y=True):
    fig, axs = plt.subplots(2, 3, figsize=(11.0, 5.8), sharex=True, sharey=shared_y)
    fig.subplots_adjust(left=.091, right=.977, bottom=.14, top=.92, hspace=.52, wspace=.22)
    return fig, list(axs.flat)


def budget_figure(best):
    fig, axes = grid5(shared_y=False)
    for ax, (model, label) in zip(axes, MODELS.items()):
        for method, (_, color, marker, ls) in METHODS.items():
            scores = [best[model, method, j]/100 for j in range(1, 6)]
            ax.plot(range(1, 6), scores, color=color, marker=marker, linestyle=ls, linewidth=1.85,
                    markersize=5.6, markerfacecolor="white", markeredgewidth=1.3)
        values = [n/100 for (m, _, _), n in best.items() if m == model]
        bottom = math.floor(min(values) - .2)
        require(max(values) < bottom + 4, "Validation panel clips a value")
        ax.set(title=label, xticks=range(1, 6), xlim=(.8, 5.2), ylim=(bottom, bottom+4),
               yticks=range(bottom, bottom+5))
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.tick_params(axis="x", labelbottom=True)
    key = axes[5]
    key.set_axis_off()
    key.legend(handles=method_handles(True), loc="center left", bbox_to_anchor=(0, .62), ncol=1, fontsize=13,
               borderaxespad=.3, handlelength=2.5, labelspacing=.35)
    key.text(.02, .04, "Each vertical scale spans four\npercentage points.", transform=key.transAxes, fontsize=11)
    fig.supxlabel("Learning rates tried", x=.52, y=.035)
    fig.supylabel("Best validation accuracy (%)", x=.012, fontsize=14)
    return fig


def draw_losses(ax, rec):
    hist = rec["history"]
    xs = [e["epoch"] for e in hist]
    ax.plot(xs, [e["train_loss"] for e in hist], "--", color=TRAIN_COLOR, linewidth=1.9, label="Training")
    ax.plot(xs, [e["val_loss"] for e in hist], "-", color=VAL_COLOR, linewidth=1.9, label="Validation")
    ax.grid(axis="y", color=GRID, linewidth=.7)


def loss_handles():
    return [Line2D([], [], color=c, linestyle=ls, linewidth=2, label=label)
            for c, ls, label in ((TRAIN_COLOR, "--", "Training"), (VAL_COLOR, "-", "Validation"))]


def loss_figure(raw):
    fig, axes = grid5()
    for ax, (model, label) in zip(axes, MODELS.items()):
        row = raw[model, "adamw", 1]
        require(row["learning_rate"] == .001 and all(e[k] <= .8 for e in row["history"]
                for k in ("train_loss", "val_loss")), "Preset rate or display range differs")
        draw_losses(ax, row)
        ax.set(title=label, xticks=(1, 5, 10, 15), xlim=(.7, 15.3), ylim=(0, .8), yticks=(0, .2, .4, .6, .8))
        ax.tick_params(axis="x", labelbottom=True)
    key = axes[5]
    key.set_axis_off()
    key.text(.05, .86, "AdamW preset", transform=key.transAxes, fontsize=15, weight="semibold")
    key.text(.05, .68, "Learning rate 0.001", transform=key.transAxes, fontsize=12)
    key.legend(handles=loss_handles(), loc="center left", bbox_to_anchor=(.015,.32), handlelength=2.65)
    fig.supxlabel("Epoch", x=.52, y=.035)
    fig.supylabel("Mean cross-entropy", x=.012, fontsize=14)
    return fig


def full_loss_page(model, raw):
    fig, axes = plt.subplots(4, 5, figsize=(13.4, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.141, right=.979, bottom=.102, top=.843, wspace=.13, hspace=.54)
    fig.text(.045,.946, MODELS[model], fontsize=22, weight="semibold")
    fig.text(.045,.915,"Training and validation loss across all 20 learning-rate trials", fontsize=12)
    fig.legend(handles=loss_handles(), loc="upper right", bbox_to_anchor=(.977,.978), ncol=2)
    for i, (method, (label, _, _, _)) in enumerate(METHODS.items()):
        for j, ax in enumerate(axes[i], 1):
            row = raw[model, method, j]
            draw_losses(ax, row)
            require(all(.04 <= e[k] <= 3 for e in row["history"] for k in ("train_loss", "val_loss")),
                    "Full curve scale clips an observation")
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator([.05, .2, 1, 3]))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set(xlim=(.7,15.3), ylim=(.04,3), xticks=(1,5,10,15))
            ax.tick_params(labelsize=9.5)
            rate = row["learning_rate"]
            rate_text = "0.001 / 3" if abs(rate - .001/3) < 1e-15 else f"{rate:g}"
            ax.set_title(f"Trial {j}  ·  LR {rate_text}" if i == 0 else f"LR {rate_text}", fontsize=11)
            if j == 1:
                ax.text(-.27,.5,label if method != "momentum" else "Momentum\nSGD",ha="right",va="center",
                        transform=ax.transAxes, weight="semibold", fontsize=11.5)
            if row["history"][-1]["val_correct"] == 1000:
                ax.text(.96, .05, "10% final val. acc.", ha="right", va="bottom", transform=ax.transAxes,
                        fontsize=8.7, color="#773C18", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    fig.supxlabel("Epoch", x=.56, y=.048, fontsize=13)
    fig.text(.045, .016, "Vertical axes show mean cross-entropy on a common logarithmic scale. Each trial ran for 15 epochs.",
             fontsize=11, color="#4E626A")
    return fig



def render(out, tables, raw, best):
    """Render report charts and the two principal quantitative slides."""
    style()
    test = {(r["model"],r["optimizer"],r["budget"]):(r["test_mean_pct"],r["test_sample_sd_pp"])
            for r in tables["test_summary.csv"]}
    for name, fig in (("test_accuracy", test_figure(test)), ("validation_budget", budget_figure(best)),
                      ("loss_curves", loss_figure(raw))):
        fig.savefig(out/f"{name}.pdf", format="pdf", dpi=220, metadata=PDF_META)
        fig.savefig(out/f"{name}.png", format="png", dpi=220, metadata=PNG_META)
        plt.close(fig)
    with PdfPages(out/"all_loss_curves.pdf", metadata=PDF_META) as book:
        for m in MODELS:
            fig = full_loss_page(m,raw)
            book.savefig(fig)
            plt.close(fig)

    summary = {(r["model"],r["optimizer"],r["budget"]):r for r in tables["test_summary.csv"]}
    pairs = []
    fig, axes = plt.subplots(1,2,sharex=True,sharey=True,figsize=(9,3.5),layout="constrained")
    for model,ax in zip(("cnn_small","mlp_large"),axes):
        a,w = summary[model,"adam",5],summary[model,"adamw",5]
        gaps = []
        for seed in SEEDS:
            gap = (w[f"correct_seed_{seed}"]-a[f"correct_seed_{seed}"])/100
            gaps.append(gap)
            pairs.append(dict(model=model,seed=seed,adamw_minus_adam_pp=gap))
        ax.barh(range(3),gaps,color=[METHODS["adamw"][1] if g>=0 else METHODS["adam"][1] for g in gaps])
        ax.axvline(0,color=INK,lw=.8)
        ax.set(yticks=range(3),yticklabels=[str(s) for s in SEEDS],title=MODELS[model],xlim=(-.34,.69))
        for i,g in enumerate(gaps):
            ax.text(g+(.012 if g>=0 else -.012),i,f"{g:+.2f}",va="center",ha="left" if g>=0 else "right")
    axes[0].set_ylabel("Matched initialization")
    axes[0].invert_yaxis()
    fig.supxlabel("Tuned AdamW minus tuned Adam (test accuracy, percentage points)")
    fig.savefig(out/"slide_paired_gaps.png",dpi=160,metadata=PNG_META)
    plt.close(fig)
    gains = [dict(model=m,sgd_tuned_minus_preset_pp=(
        summary[m,"sgd",5]["test_correct_sum"]-summary[m,"sgd",1]["test_correct_sum"])/300) for m in MODELS]
    fig,ax=plt.subplots(figsize=(7.8,3.7),layout="constrained")
    values=[r["sgd_tuned_minus_preset_pp"] for r in gains]
    ax.barh(list(MODELS.values()),values,color=METHODS["sgd"][1])
    ax.invert_yaxis()
    ax.set_xlabel("Tuned minus preset SGD (test accuracy, percentage points)")
    ax.set_xlim(0,2.27)
    for idx,val in enumerate(values):
        ax.text(val+.025,idx,f"+{val:.2f}",va="center")
    fig.savefig(out/"slide_sgd_gains.png",dpi=160,metadata=PNG_META)
    plt.close(fig)
    return {"slide_paired_gaps.csv":pairs,"slide_sgd_gains.csv":gains}
