# Third case study: maize soil-amendment trial, Siaya, western Kenya (season 3, 2025)

Data: Meyer zu Drewer, J., Roobroeck, D., Maritim, G. K., Lotz, S., Kammann, C., Hartmann, J., Broszat, M.,
Schmidt, H.-P., & Hagemann, N. (2026). Data for: Effect of biochar and basanite on maize yield, fertilizer
efficiency and phosphorus sorption in a tropical Oxisol (PyMiCCS Kenya field trial) [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.19929127. Licence of the data: CC BY 4.0.

`kenya_season3_plot_table.csv` (and the season-2 table, not analysed) are derived from
`Data_Meyer_zu_Drewer_Kenya.csv` by `build_kenya_table.py` (long-to-wide reshaping; no value is changed).

Design: one factor (9 amendment treatments) x 3 replicates; target = season-3 grain yield; early
predictors = Striga counts at weeks 6, 8 and 10. Two assumptions are not stated in the archive readme
and are recorded in `kenya.yaml`: Striga weeks are counted from sowing, and the replicate index is the block.

Re-run:

```
python -m agritrial_ml run case_studies/kenya/kenya.yaml --out results/kenya
```

`results/` holds the outputs reported in the manuscript (Section 4.8). The y-permutation tests for SVR and
RF on set E56 were added after the first run and are reported as post hoc.
