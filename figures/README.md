# Figures

One script per figure draws its panels from the paper's data files and puts them on the page. Commands: [front page](../README.md#redraw-a-figure).

- **Find a panel:** Fig. 2C is drawn by `panel_C` in `Fig2/code/fig2.py` from the sheet `Fig. 2C` of Data S2. Panels with images or two plots have
  functions of another name (`images_B`, `plot_bands`).
- **Find its values:** the scripts of the last column are in `pipeline/derive/<figure>/`. `sheets.py` there arranges the values like the sheets of the data files.
- **Find its test:** [`docs/P_VALUES.md`](../docs/P_VALUES.md).

| Figure | Data | Values and images made by |
|---|---|---|
| 1 | S1 | B `b_side_view.py`, `b_outlines.py`, `_b_3d.py`. D `trend.py`. C, E, G to I `sheets.py` |
| 2 | S2 | A `ripley_tables.py`. B to D `sheets.py`. E `e_images.py`. E′, F `snapshot_tables.py` |
| 3 | S3 | B, C, E, F `bcef_hras_tables.py`. B `b_images.py`. D `d_images.py`. G `g_images.py`. G′ `gprime_density.py`, `gprime_bands.py`. H `h_maps.py`. H′ `hprime_radial_binned.py` |
| 4 | S4 | A, H `ah_images.py`. B `b_cells_pi.py`. C `c_nuclei_depth_pi.py`, `c_k14_nuclei_depth_pi.py`. D `d_cells_census.py`. E `e_tracks.py`. F `f_pi_dynamics_3tp.py`. G `g_pi_dynamics_dist.py`. H′ `hprime_cells_pi.py`. I `i_images.py` |
| 5 | S5 | A `a_tiles.py`. B `b_tiles.py`. C `c_change_per_mouse.py`. D `d_density.py`. E, F `ef_k10_tables.py`. G `g_polarized_frac.py` |
| 6 | S2 | a drawing with one plot from `Fig. 2B` (only the plot is drawn here) |
| S1 | S6 | B to E `benchmark_tables.py` |
| S2 | S7 | `sheets.py` |
| S3 | S8 | A `../Fig3/bcef_hras_tables.py`. B `b_green_tiles.py`. C `c_mfi.py`. D `d_recovery_counts.py`. E `e_fractional_depth.py`. F `f_area_exposed.py`, `f_tiles.py` |
| S4 | S9 | B `b_pi_picks_pooled.py`. D `d_k14.py`. E `e_edu.py`. F `f_ring_window.py`. G `../Fig4/e_tracks.py`. H `h_dynamic_vs_noise_random.py`. J `../Fig4/i_images.py` |
| S5 | S10 | A, B `ab_change.py`. C `c_tiles.py`. D, E `de_stacking.py` |

## The pages

- The microscopy images are not in this repository (`EXPORT.txt` lists them). Gray boxes stand in their places.
- `VERSION` in each folder holds the MD5 checksum of the page. Without the images only figs. S1 and S2 can match it.
- Figs. 1 to 5 are drawn without their titles. With the images, everything else on Figs. 1, 3 and 6 and figs. S1, S3 and S4 is identical to
  the paper's pages, and the others show the same values.
- Two numbers are not in the data files and stand in the scripts: the median in fig. S1C and the thickness of the control epidermis in Fig. 5F, G.
