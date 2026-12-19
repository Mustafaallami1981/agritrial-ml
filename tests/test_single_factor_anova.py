"""Single-factor designs: the ANOVA is a randomized-complete-block ANOVA on plot rows (SYNTHETIC data)."""
import numpy as np
import pandas as pd
import yaml
from conftest import FIX
from agritrial_ml.runner import run


def test_single_factor_rcbd_anova(tmp_path):
    rng = np.random.default_rng(3)
    t, b = 5, 3
    rows = [{"block": f"b{j}", "trt": f"t{i}", "x_early": rng.normal(10 + i, 1), "x_mid": rng.normal(3, 1),
             "x_late": rng.normal(50, 5), "yield": 5 + 0.4 * i + 0.3 * j + rng.normal(0, 0.3)}
            for j in range(b) for i in range(t)]
    df = pd.DataFrame(rows)
    df.to_csv(tmp_path / "one.csv", index=False)
    cfg = yaml.safe_load((FIX / "f05_missing_target.yaml").read_text())
    cfg["data"]["file"] = "one.csv"
    cfg["design"]["factors"] = {"T": 1}
    for v, c in zip(cfg["variables"], (2, 3, 4, 5)):
        v["column"] = c
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    run(tmp_path / "c.yaml", tmp_path / "out", n_perm_override=3, skip=("permutations", "subset", "cv_comparison"))
    a = pd.read_csv(tmp_path / "out" / "anova_treatment_means.csv").set_index("variable")
    # hand-computed RCBD F for the target
    y = df.pivot(index="trt", columns="block", values="yield").to_numpy()
    g = y.mean()
    ss_t = b * ((y.mean(1) - g) ** 2).sum()
    ss_b = t * ((y.mean(0) - g) ** 2).sum()
    ss_e = ((y - g) ** 2).sum() - ss_t - ss_b
    f = (ss_t / (t - 1)) / (ss_e / ((t - 1) * (b - 1)))
    assert np.isclose(a.loc["yield", "F_T"], f)
    assert {"ss_share_block", "ss_share_residual"} <= set(a.columns)
