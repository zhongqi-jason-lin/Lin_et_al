# Statistical tests

One row per panel. Each script name links to its file. `tests/test_p_values.py` computes the P values again and compares them with the sheets
"P values" of the paper's data files. This leaves out three that come from random draws: the one of the Methods and the two of fig. S5E. The paper's
P values are those of the scripts in the table. `d_density.py`, `ab_change.py` and `de_stacking.py` in `pipeline/derive/` also run the t-tests of
Fig. 5D and fig. S5A, B, D.

- **Unit:** what the test counts.
- **Sheet:** the sheet of the paper's data files (Data S1 to S10) from which the test starts.

| Panel | Test | Unit | Computed by | Sheet |
|---|---|---|---|---|
| Fig. 1E | Spearman correlation | cell (pooled) | [`fig1.py`](../figures/Fig1/code/fig1.py), `size_and` | `Fig. 1E cells` |
| Fig. 2A | permutation test per mouse combined over mice (Stouffer), Holm | mouse | [`_ripley.py`](../pipeline/derive/Fig2/_ripley.py), `dagger_rows` | `Fig. 2A ripley per mouse`: the z of each mouse from 49,999 shuffles of the modality labels among its ever-active cells |
| Methods (ever-active cells) | two-sided permutation test over all distances | mean over the 4 fields | [`_ripley.py`](../pipeline/derive/Fig2/_ripley.py), `active_test` | `P values`: the draws need all cells of the four mice |
| Fig. 3B, C | linear mixed model with Kenward-Roger F-test | mouse | [`kenward_roger.py`](../code/styling/kenward_roger.py), `condition_test` | `Fig. 3B`, `Fig. 3C` |
| Fig. 3E | linear mixed model with Kenward-Roger F-test | mouse | [`kenward_roger.py`](../code/styling/kenward_roger.py), `condition_test` | `Fig. 3E` |
| Fig. 3G′, H′ | one-sample t-test on each mouse's slope over distance | mouse | [`fig3.py`](../figures/Fig3/code/fig3.py), `distance_test` | `Fig. 3G′`, `Fig. 3H′` |
| Fig. 4B | one-way ANOVA, Tukey | cell | [`fig4.py`](../figures/Fig4/code/fig4.py), `tukey_test` | `Fig. 4B` |
| Fig. 4B legend (polarized K10 v random K14) | one-way ANOVA, Tukey | cell | [`fig4.py`](../figures/Fig4/code/fig4.py), `tukey_test` | `Fig. 4B` |
| Fig. 4C | Welch's t-test on each mouse's slope over 5-19 µm | mouse | [`fig4.py`](../figures/Fig4/code/fig4.py), `height_test` | `Fig. 4C slopes` |
| Fig. 4D | one-sample t-test on each mouse's slope | mouse | [`fig4.py`](../figures/Fig4/code/fig4.py), `distance_test` | `Fig. 4D per mouse` |
| Fig. 4E | Spearman correlation | cell (pooled) | [`fig4.py`](../figures/Fig4/code/fig4.py), `pi_and_track_length` | `Fig. 4E` |
| Fig. 4H′ | unpaired t-test | cell | [`fig4.py`](../figures/Fig4/code/fig4.py), `protein_index` | `Fig. 4H′` |
| Fig. 5C | Welch's t-test | mouse | [`fig5.py`](../figures/Fig5/code/fig5.py), `suprabasal_change` | `Fig. 5C` |
| Fig. 5D | Welch's t-test | mouse | [`fig5.py`](../figures/Fig5/code/fig5.py), `edu_density` | `Fig. 5D` |
| Fig. 5F | Welch's t-test on the change in the curve's center of mass | mouse | [`fig5.py`](../figures/Fig5/code/fig5.py), `center_of_mass_tests` | `Fig. 5F test` |
| Fig. 5G | Welch's t-test on the change in each mouse's slope over 0.40-0.80 | mouse | [`fig5.py`](../figures/Fig5/code/fig5.py), `slope_tests` | `Fig. 5G test` |
| fig. S2F | one-sample t-test on each mouse's Spearman coefficient | mouse | [`s2.py`](../figures/S2/code/s2.py), `test_of_cells` | `fig. S2F spearman` |
| fig. S3A | linear mixed model with Kenward-Roger F-test | mouse | [`kenward_roger.py`](../code/styling/kenward_roger.py), `condition_test` | `fig. S3A` |
| fig. S3C | Welch's t-test | mouse | [`s3.py`](../figures/S3/code/s3.py), `k10_protein` | `fig. S3C` |
| fig. S3D | one-sample t-test against 100%, Holm | mouse | [`s3.py`](../figures/S3/code/s3.py), `cells_back` | `fig. S3D` |
| fig. S3F | paired t-test on logarithms | mouse | [`s3.py`](../figures/S3/code/s3.py), `exposed_area` | `fig. S3F` |
| fig. S4G | Mann-Whitney U test | cell (pooled) | [`s4.py`](../figures/S4/code/s4.py), `track_lengths` | `fig. S4G` |
| fig. S4H | paired t-test (v noise alone and v random at 12 h and at 24 h) | mouse | [`s4.py`](../figures/S4/code/s4.py), `dynamic_cells` | `fig. S4H` |
| fig. S5A | Welch's t-test | mouse | [`s5.py`](../figures/S5/code/s5.py), `change` | `fig. S5A` |
| fig. S5B | Welch's t-test | mouse | [`s5.py`](../figures/S5/code/s5.py), `change` | `fig. S5B` |
| fig. S5D | Welch's t-test | mouse | [`s5.py`](../figures/S5/code/s5.py), `stacking` | `fig. S5D` |
| fig. S5E | Spearman correlation with permutation P | mouse | [`de_stacking.py`](../pipeline/derive/S5/de_stacking.py), `perm_test` | `P values`: 100,000 random permutations of `fig. S5E` |
