"""Figures 2-5 of the manuscript, drawn only from agritrial-ml outputs and from the package itself.
Usage: python make_figures.py REPO_DIR CASE1_OUT_DIR OUT_DIR
CASE1_OUT_DIR = outputs of `run(configs/maize_spring2024.yaml)` (performance, predictions, cv_comparison)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

repo, c1, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(exist_ok=True)
sys.path.insert(0, str(repo))
from agritrial_ml.config import load_config
from agritrial_ml.runner import load_and_validate
from agritrial_ml.design import treatment_means, apply_scope, build
from agritrial_ml.models import make_model
from agritrial_ml.evaluation import grouped_predictions, metrics

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
REN = {"E30": "E45", "C30": "C45"}
cases = {"T1 all 25": (c1, "all25"), "T1 without weedy": (c1, "excl_h1"),
         "T2 Brazil": (repo / "case_studies/arataca/results", "all"), "T3 Kenya": (repo / "case_studies/kenya/results", "all")}

def save(fig, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(out / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)

# ---- Figure 2: random 5-fold vs leave-one-treatment-out on plot rows
rows = []
for lab, (d, sc) in cases.items():
    cv = pd.read_csv(d / "cv_comparison.csv"); cv = cv[cv.scope == sc]
    for m in ["Ridge", "SVR", "RF"]:
        r = cv[(cv.model == m) & cv.design.str.startswith("random")].iloc[0]
        l = cv[(cv.model == m) & cv.design.str.startswith("leave")].iloc[0]
        rows.append((f"{lab} · {m}", r.R2, r.R2_sd, l.R2))
fig, ax = plt.subplots(figsize=(6.6, 5.2))
lo, hi = -1.0, 1.0
for i, (lab, rm, rsd, lv) in enumerate(rows[::-1]):
    y = i
    ax.plot([max(min(rm, lv), lo), min(max(rm, lv), hi)], [y, y], color="#c8c8c8", lw=2, zorder=1)
    for v, c, mk in [(rm, ORANGE, "o"), (lv, BLUE, "s")]:
        if v < lo:
            ax.annotate(f"{v:.2f}", (lo, y), xytext=(lo + 0.02, y + 0.28), fontsize=7, color=INK2)
            ax.plot(lo, y, marker="<", color=c, ms=7, zorder=3)
        else:
            ax.plot(v, y, marker=mk, color=c, ms=7, mec=SURF, mew=1.2, zorder=3)
    if rm >= lo:
        ax.errorbar(rm, y, xerr=rsd, color=ORANGE, lw=1, capsize=2, zorder=2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
ax.set_xlim(lo - 0.05, hi); ax.axvline(0, color=INK2, lw=0.8)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel("R² on plot rows")
ax.plot([], [], "o", color=ORANGE, label="random 5-fold (mean ± SD, 10 repeats)")
ax.plot([], [], "s", color=BLUE, label="leave-one-treatment-out")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=8)
save(fig, "Figure_2_random_vs_grouped")

# ---- Figure 3: LOTO R2 by predictor set (timing tiers) and model, treatment means
cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
fig, axs = plt.subplots(1, 4, figsize=(11, 3.4), sharey=False)
for ax, (lab, (d, sc)) in zip(axs, cases.items()):
    p = pd.read_csv(d / "performance.csv"); p = p[(p.scope == sc) & (p.set != "-")]
    p["set"] = p.set.replace(REN)
    sets = list(dict.fromkeys(p.set)); models = ["LR", "Ridge", "SVR", "RF"]
    M = np.array([[p[(p.set == s) & (p.model == m)].R2.iloc[0] for m in models] for s in sets])
    base = pd.read_csv(d / "performance.csv"); base = base[(base.scope == sc) & (base.model == "baseline")].R2.iloc[0]
    ax.imshow(np.clip(M, -1, 1), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(len(sets)):
        for j in range(len(models)):
            v = M[i, j]; t = "< −1" if v < -1 else f"{v:.2f}"
            ax.text(j, i, t, ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(models, fontsize=8); ax.set_yticks(range(len(sets))); ax.set_yticklabels(sets, fontsize=8)
    ax.set_title(f"{lab}\n(baseline {base:.2f})", fontsize=9, color=INK)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1))
cb = fig.colorbar(sm, ax=axs, fraction=0.015, pad=0.01); cb.set_label("LOTO R² (clipped at −1)", fontsize=8); cb.outline.set_visible(False)
save(fig, "Figure_3_loto_by_set")

# ---- Figure 4: permutation null distributions recomputed with the package (same seed, same RNG calls)
def null_dist(cfg_path, scope_name, set_name, model_name, kind, n):
    cfg = load_config(cfg_path); df, prov, X, findings, prof = load_and_validate(cfg)
    if cfg.design.get("drop_missing_target"):
        keep = X[cfg.target.code].notna().to_numpy(); df, X = df[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    tab = apply_scope(treatment_means(df, X, cfg), next(s for s in cfg.scopes if s["name"] == scope_name))
    D = build(tab, cfg); Xs = D.sets[set_name]; m = make_model(cfg.models[model_name])
    seed = int(cfg.evaluation.get("seed", 2026)); rng = np.random.default_rng(seed)
    obs = metrics(D.y, grouped_predictions(m, Xs.to_numpy(float), D.y, D.groups))["R2"]; null = []
    if kind == "y":
        for _ in range(n):
            yp = D.y[rng.permutation(len(D.y))]; null.append(metrics(yp, grouped_predictions(m, Xs.to_numpy(float), yp, D.groups))["R2"])
    else:
        fixed, perm = D.blocks[set_name]; F, P = Xs[fixed].to_numpy(float), Xs[perm].to_numpy(float)
        for _ in range(n):
            Xp = np.hstack([F, P[rng.permutation(len(D.y))]]); null.append(metrics(D.y, grouped_predictions(m, Xp, D.y, D.groups))["R2"])
    null = np.array(null); return obs, null, (np.sum(null >= obs) + 1) / (n + 1)
tests = [("T1 all 25: block test, C45 Ridge", repo / "configs/maize_spring2024.yaml", "all25", "C30", "Ridge", "block", 999),
         ("T1 all 25: block test, C45 SVR", repo / "configs/maize_spring2024.yaml", "all25", "C30", "SVR", "block", 999),
         ("T2 Brazil: y test, A LR", repo / "case_studies/arataca/arataca.yaml", "all", "A", "LR", "y", 999),
         ("T3 Kenya: y test, E56 SVR (post hoc)", repo / "case_studies/kenya/kenya.yaml", "all", "E56", "SVR", "y", 999)]
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0)); fig.subplots_adjust(wspace=0.25)
rec = []
for ax, (lab, cp, sc, st, mo, kind, n) in zip(axs, tests):
    obs, null, p = null_dist(cp, sc, st, mo, kind, n); rec.append((lab, obs, p))
    lo_ = -3.0 if null.min() < -3 else null.min()
    ax.hist(np.clip(null, lo_, None), bins=40, color="#84b9f3", edgecolor=SURF, linewidth=0.4)
    nlow = int(np.sum(null < lo_))
    if nlow:
        ax.text(0.14, 0.80, f"{nlow} of {n} values < {lo_:.0f}\n(shown in the first bin)", transform=ax.transAxes, fontsize=6.5, color=INK2)
    ax.axvline(obs, color=ORANGE, lw=2)
    ax.set_title(f"{lab}\nobserved R² = {obs:.3f}, p = {p:.3f}", fontsize=8.5, color=INK)
    ax.set_xlabel("LOTO R² under permutation"); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
save(fig, "Figure_4_permutation_nulls")
pd.DataFrame(rec, columns=["test", "R2_observed", "p_recomputed"]).to_csv(out / "figure4_check.csv", index=False)

# ---- Figure 5: observed vs LOTO-predicted treatment means for one model per trial
sel = [("T1 all 25: A, LR", c1, "all25", "A", "LR", "t/ha"), ("T2 Brazil: C55, Ridge", repo / "case_studies/arataca/results", "all", "C55", "Ridge", "kg/ha"),
       ("T3 Kenya: E56, RF", repo / "case_studies/kenya/results", "all", "E56", "RF", "t/ha")]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6)); fig.subplots_adjust(wspace=0.45)
for ax, (lab, d, sc, st, mo, unit) in zip(axs, sel):
    pr = pd.read_csv(d / "predictions.csv"); pr = pr[(pr.scope == sc) & (pr.set == st) & (pr.model == mo)]
    r2 = metrics(pr.observed.to_numpy(), pr.predicted.to_numpy())["R2"]
    v = np.r_[pr.observed, pr.predicted]; a, b = v.min(), v.max(); pad = 0.06 * (b - a)
    ax.plot([a - pad, b + pad], [a - pad, b + pad], color=INK2, lw=0.8, ls="--")
    ax.scatter(pr.observed, pr.predicted, s=36, color=BLUE, edgecolor=SURF, linewidth=1.2, zorder=3)
    ax.set_xlim(a - pad, b + pad); ax.set_ylim(a - pad, b + pad); ax.set_aspect("equal")
    ax.set_title(f"{lab}\nR² = {r2:.2f}, n = {len(pr)}", fontsize=8.5, color=INK)
    ax.set_xlabel(f"observed yield ({unit})"); ax.set_ylabel(f"LOTO prediction ({unit})")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, "Figure_5_observed_vs_predicted")
print(pd.read_csv(out / "figure4_check.csv"))
