# Method correspondence

Each script name links to its file.

| Methods | Script | Look for |
|---|---|---|
| **Image processing** | [`revisit_pipeline.py`](../01_image_processing/revisit_pipeline.py) (revisit snapshots), [`timelapse_pipeline.py`](../01_image_processing/timelapse_pipeline.py) (time-lapse movies) | the steps in `01_image_processing/README.md` |
| **Transcription-site detection** | the same two scripts and [`census.py`](../03_measurements/k14_control_pi_census/census.py) (K14MS2 mice) | `run_active_site_analysis`, `run_step6_foci`. Cutoff: 0.99 quantile (`NULL_Q` in the two scripts and `NULL_QUANTILE` in `census.py`). Neighbors that reach it: at least 20 at the visits, 16 in the movies (`MIN_NEIGHBORS_ABOVE_THR`), 23 in the K14MS2 mice (`MIN_NEIGHBORS`) |
| **Detector against manual annotation** (fig. S1) | [`manual_vs_detector_benchmark/`](../03_measurements/manual_vs_detector_benchmark) | |
| **Burst calling** | [`timelapse_pipeline.py`](../01_image_processing/timelapse_pipeline.py) | `run_step7_bursts` |
| **Burst size in the 180-min window** | [`timelapse.py`](../pipeline/derive/common/timelapse.py) | `bursts_in_window` |
| **Bursting modalities** (cutpoints) | [`timelapse.py`](../pipeline/derive/common/timelapse.py) | `natural_break_cutpoints` |
| **Clustering of modalities** (Fig. 2A) | [`_ripley.py`](../pipeline/derive/Fig2/_ripley.py) | `area_test`, `stouffer` |
| **Shannon's entropy and number of groups** (fig. S2C, D) | [`sheets.py`](../pipeline/derive/S2/sheets.py) of fig. S2 | `entropy`, `bic` |
| **Epidermal thickness and cell numbers** | [`bcef_hras_tables.py`](../pipeline/derive/Fig3/bcef_hras_tables.py), [`c_change_per_mouse.py`](../pipeline/derive/Fig5/c_change_per_mouse.py), [`ab_change.py`](../pipeline/derive/S5/ab_change.py) | |
| **Basal and suprabasal boundary** | [`plot_style.py`](../code/styling/plot_style.py) | `LAYER_BOUNDARIES` (8.5 and 13.5 µm) |
| **Laser ablation: distance bands** | [`ablation.py`](../pipeline/derive/common/ablation.py) | `BANDS_UM` (0-20, 20-60, 60-100 µm) |
| **Suprabasal area exposed** (fig. S3F) | [`f_area_exposed.py`](../pipeline/derive/S3/f_area_exposed.py) | |
| **Polarization index** | [`polarization.py`](../03_measurements/common/perinuclear_polarization/polarization.py) | `polarization_index` |
| **Transcript polarization cutoff** (0.224) | [`s4.py`](../figures/S4/code/s4.py) | `crossover` |
| **Random K14 cells drawn 5,000 times** (Fig. 4B) | [`b_k14_draws.py`](../pipeline/derive/Fig4/b_k14_draws.py) | |
| **Protein polarization index** | [`k10mng_protein_polarization/`](../03_measurements/k10mng_protein_polarization), [`k10mng_unmix/`](../03_measurements/k10mng_unmix) | |
| **Protein polarization cutoff** (0.222) | [`page_polarization_cutoff.py`](../pipeline/derive/Fig4/page_polarization_cutoff.py) | `crossover` |
| **Conversion rates and dynamic cells** (Fig. 4F, G) | [`sheets.py`](../pipeline/derive/Fig4/sheets.py) of Fig. 4 | `conversion`, `dynamics` |
| **EDU count** | [`edu.py`](../pipeline/derive/common/edu.py) | `edu_tops` |
| **EDUs counted by the rule and manually** | [`d_tops_by_hand.py`](../pipeline/derive/Fig5/d_tops_by_hand.py) | |
| **Nucleus stacking** (fig. S5D, E) | [`stacking.py`](../03_measurements/nucleus_stacking/stacking.py), [`de_stacking.py`](../pipeline/derive/S5/de_stacking.py) | `stacked`, `chain`, `welch`, `perm_test` |
| **Dynamic cells against noise and random** (fig. S4H) | [`h_dynamic_vs_noise_random.py`](../pipeline/derive/S4/h_dynamic_vs_noise_random.py) | |

## Words the code uses

| Word | Meaning |
|---|---|
| **column** | an epidermal differentiation unit (EDU) |
| **focus, foci** | a transcription site |
| **class** | a bursting modality: low, mid or high |
| **depth** | distance above the collagen plane. A larger value is closer to the skin surface. |
| **PI** | polarization index |
| **field, visit** | one imaged area of a mouse and one time it was imaged |
| **`0h`, `2weeks`** | day 3 and day 17 of the E-cadherin mice in the names of folders. `168h` is 7 days after the first visit. |
| **Ecad-cKO, cKO** | Ecad-homo |
| **mouse 1, 2, 3** | Scripts number the biological replicates, while Data S1 to S10 list the same replicates by their lab IDs. |
