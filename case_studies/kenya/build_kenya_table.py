"""Build plot tables (one per season) for the third case study from the Zenodo archive; no value is changed.

Source: Meyer zu Drewer et al. (2026), https://doi.org/10.5281/zenodo.19929127 (CC BY 4.0),
file Data_Meyer_zu_Drewer_Kenya.csv (long format: parameter;treatment;subgroup;replicate;value).
Usage: python build_kenya_table.py Data_Meyer_zu_Drewer_Kenya.csv OUTDIR  (writes season-2 and season-3 tables; season 3 is analysed)
"""
import sys
from pathlib import Path
import pandas as pd

src, outdir = sys.argv[1], Path(sys.argv[2])
k = pd.read_csv(src, sep=";", skiprows=1)
k = k[k.replicate <= 3]                      # plot replicates 1-3 (rows 4-9 are root/soil sub-samples)
ordinal = {2: "2nd", 3: "3rd"}
for s in (2, 3):
    y = k[k.parameter == f"Grain Yield {ordinal[s]} season t ha"][["treatment", "replicate", "value"]].rename(columns={"value": "grain_yield_t_ha"})
    st = k[k.parameter == f"Stover Yield {ordinal[s]} season t ha"][["treatment", "replicate", "value"]].rename(columns={"value": "stover_yield_t_ha"})
    sg = k[k.parameter == f"Striga count season {s}"].copy()
    sg["col"] = "striga_" + sg.subgroup.str.replace(" ", "").str.lower()      # striga_week2 ... striga_week14
    sg = sg.pivot_table(index=["treatment", "replicate"], columns="col", values="value").reset_index()
    sg = sg[["treatment", "replicate"] + sorted([c for c in sg.columns if c.startswith("striga_")], key=lambda c: int(c[11:]))]
    t = y.merge(st, on=["treatment", "replicate"], how="left").merge(sg, on=["treatment", "replicate"], how="left")
    t = t.sort_values(["replicate", "treatment"]).reset_index(drop=True)
    assert len(t) == 27, len(t)
    t.to_csv(outdir / f"kenya_season{s}_plot_table.csv", index=False)
    print(s, t.shape)
