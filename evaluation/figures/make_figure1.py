"""Figure 1: architecture of agritrial-ml (modules and outputs). Schematic only; no data."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK, INK2, BLUE, SOFT, OUT = "#191919", "#666666", "#257de0", "#e8f1fc", "#ffffff"
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 11.4); ax.set_ylim(0, 4.6); ax.axis("off")
def box(x, y, w, h, title, mod, body, fc=SOFT, ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w/2, y + h - 0.18, title, ha="center", va="top", fontsize=10, weight="bold", color=INK)
    if mod: ax.text(x + w/2, y + h - 0.48, mod, ha="center", va="top", fontsize=7.5, color=INK2, family="monospace")
    ax.text(x + w/2, y + h - 0.78, body, ha="center", va="top", fontsize=8, color=INK, linespacing=1.3)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5))
steps = [("1 Read", "config.py, io.py", "YAML config;\nplot table\n(xls, xlsx, csv);\nSHA-256 of input"),
         ("2 Validate", "validation.py", "rules V01-V11:\nschema, missing,\nranges, derived\ncolumns, copied\nreplicates"),
         ("3 Design", "design.py", "unit (treatment\nmeans or plots);\ngroups; scopes;\npredictor sets by\nmeasurement day"),
         ("4 Model", "models.py", "sklearn Pipeline:\nscaling and\nselection fitted\ninside training\nfolds"),
         ("5 Evaluate", "evaluation.py", "leave-one-\ntreatment-out with\noverlap check;\ny- and block-\npermutation tests"),
         ("6 Export", "runner.py", "all tables;\nexclusion log;\nrun manifest\n(hashes, versions,\nseed)")]
w, h, gap, y0 = 1.6, 2.35, 0.24, 1.9
for i, (t, m, b) in enumerate(steps):
    x = 0.2 + i * (w + gap); box(x, y0, w, h, t, m, b)
    if i < 5: arrow(x + w + 0.02, y0 + h/2, x + w + gap - 0.02, y0 + h/2)
# stop on error
x2 = 0.2 + (w + gap)
ax.add_patch(FancyBboxPatch((x2, 0.35), w, 1.05, boxstyle="round,pad=0.02,rounding_size=0.1", fc=OUT, ec="#ec4647", lw=1.4))
ax.text(x2 + w/2, 0.88, "any error:\nrun stops,\nno model output", ha="center", va="center", fontsize=8, color=INK)
arrow(x2 + w/2, y0 - 0.02, x2 + w/2, 1.42)
xo = 0.2 + 5 * (w + gap)
outs = "performance, predictions,\npermutation tests, random vs\ngrouped comparison, ANOVA,\nvalidation report, exclusions"
ax.add_patch(FancyBboxPatch((xo - 1.75, 0.35), 3.5, 1.05, boxstyle="round,pad=0.02,rounding_size=0.1", fc=OUT, ec="#8a9aa9", lw=1.2))
ax.text(xo, 0.88, outs, ha="center", va="center", fontsize=8, color=INK)
arrow(xo + w/2, y0 - 0.02, xo + w/2, 1.42)
fig.savefig("Figure_1_architecture.png", dpi=300, bbox_inches="tight"); fig.savefig("Figure_1_architecture.pdf", bbox_inches="tight")
