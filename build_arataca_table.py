"""Build the plot table of the second case study from the Zenodo archive (no value is changed).

Source: Machado et al. (2026), https://doi.org/10.5281/zenodo.25339448 (CC BY 4.0),
file Maize_N_timing_Brazil_data_v1.zip, unzipped into SRC.
Usage: python build_arataca_table.py SRC OUT.csv
"""
import sys
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
d = f"{src}/data/arataca/"
y = pd.read_csv(d + "base_produtividade_arataca_32_planejadas_28_analisadas.csv").rename(
    columns={"N_antecipado_kg_N_ha": "PreN", "N_cobertura_kg_N_ha": "TopN", "bloco": "Bloco",
             "produtividade_kg_ha": "yield_kg_ha"})[["PreN", "TopN", "Bloco", "yield_kg_ha"]]
c = pd.read_csv(d + "base_componentes_rendimento_arataca_32_parcelas.csv").rename(columns={"NANT": "PreN", "NOC": "TopN"})
m = pd.read_excel(d + "dry_matter_nni/base_mestra_MS_N_Ncrit_NNI_96_observacoes_55_87_118DAS.xlsx",
                  sheet_name="Base_MS_N_Ncrit_NNI")
w = m.pivot_table(index=["PreN", "TopN", "Bloco"], columns="DAS", values=["MS_Mg_ha", "N_g_kg", "NNI"])
w.columns = [f"{a}_{b}DAS" for a, b in w.columns]
t = (y.merge(w.reset_index(), on=["PreN", "TopN", "Bloco"], how="left")
      .merge(c, on=["PreN", "TopN", "Bloco"], how="left")
      .sort_values(["Bloco", "PreN", "TopN"]).reset_index(drop=True))
assert len(t) == 32
t.to_csv(out, index=False)
print(f"wrote {out}: {t.shape}")
