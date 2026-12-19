"""design.drop_missing_target: plots with a missing target are dropped and recorded (SYNTHETIC fixture f05)."""
import shutil
import pandas as pd
import yaml
from conftest import FIX
from agritrial_ml.runner import run


def test_drop_missing_target(tmp_path):
    shutil.copy(FIX / "f05_missing_target.csv", tmp_path / "f05_missing_target.csv")
    cfg = yaml.safe_load((FIX / "f05_missing_target.yaml").read_text())
    cfg["design"]["drop_missing_target"] = True
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    m = run(tmp_path / "c.yaml", tmp_path / "out", n_perm_override=3)
    rep = pd.read_csv(tmp_path / "out" / "validation_report.csv")
    assert not (rep.severity == "error").any()
    ex = pd.read_csv(tmp_path / "out" / "excluded_rows.csv")
    assert len(ex) == 1 and ex.reason.str.contains("missing").all()
    assert "performance.csv" in m["outputs_sha256"]
