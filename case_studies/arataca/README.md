# Second case study: Arataca maize nitrogen-timing trial (2018/19)

Data: Machado, A. B., et al. (2026). Maize response to anticipated and topdressed nitrogen in two
Brazilian field experiments (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25339448
Licence of the data: CC BY 4.0. `arataca_plot_table.csv` is derived from that archive by
`build_arataca_table.py` (a join on block x treatment; no value is changed).

Re-run:

```
python -m agritrial_ml run case_studies/arataca/arataca.yaml --out results/arataca
```

`results/` holds the outputs reported in the manuscript (Section 4.7).
