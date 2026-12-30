# 03 Measurements

The analyses between the image processing and the paper's data files. Each script says at its top what it measures, its inputs, its output and its
command. `pipeline/derive/` turns the results into the values of the data files.

| Folder | What it measures | Panels |
|---|---|---|
| `common/perinuclear_polarization/` | the transcript polarization index that the folders below use | |
| `pi_timecourse/` | the index of every ever-active time-lapse cell in each frame of the analysis window | fig. S4H |
| `pi_reliability/` | agreement of the index with blind classification by eye | Methods |
| `k14_control_pi_census/` | the index and the transcription call of every nucleus of the K14MS2 fields | Fig. 4B, C |
| `k14_hair_follicle_outlines/` | the hair follicles of these fields (drawn manually between its two scripts) | Fig. 4B, C, fig. S4D |
| `k14_s4d_inputs/`, `k14_nucleus_height_above_collagen/` | K14 transcription per layer | fig. S4D |
| `k10mng_unmix/` | nucleus masks of the K10-mNeonGreen fields without the mNeonGreen bleed-through | Fig. 4H′, I, fig. S4J |
| `k10mng_protein_polarization/` | the polarization index of the K10 protein on these masks | Fig. 4H′, I, fig. S4J |
| `polarity_track_annotation/` | the cells followed manually over 24 h | Fig. 4E to G |
| `k10_example_tile_source_regions/` | the image regions the example cells are cut from | Fig. 4A, H |
| `ablation_centers/` | the ablation centers: `export_images.py`, `annotate_centers.py` (manual), `map_centers.py` | Fig. 3G to H′, fig. S3D to F |
| `ecad_tables/` | nuclei, K10 transcription, thickness and polarization of the E-cadherin mice | Fig. 5C, E to G, fig. S5A, B, E |
| `nucleus_stacking/` | how often suprabasal nuclei are stacked compared with random packing | fig. S5D, E |
| `ecad_control_sideview/` | side views of the control mouse through its EDU columns | Fig. 5B |
| `manual_vs_detector_benchmark/` | the image pipeline against manual scoring | fig. S1B to E |

**Run:** each script runs in its own folder in the `cellpose` environment (`requirements.txt`) with `LIN_DATA_ROOT` set to the data root.

## Manual annotation
Available on request.

| What | Tool | Panels |
|---|---|---|
| Selected nuclei of each ablated region | napari | Fig. 3H, fig. S3D, F |
| Clicked ablation centers | napari | Fig. 3G to H′, fig. S3D to F |
| K10 cells classified as polarized or uniform | Fiji | Fig. 4B, H′, fig. S4B |
| K10MS2 cells followed over 24 h and the tracks left out | napari | Fig. 4E to G, fig. S4G, H |
| Cells classified by eye while blind to the index | answer sheets | Methods |
| K10-mNeonGreen cells followed over 48 h | napari | Fig. 4I, fig. S4J |
| Drawn hair follicles | napari | see `../02_annotation/` |
| Corrected top nuclei of the EDU columns | napari | Fig. 4D, E, G, Fig. 5B, fig. S4E, F, Methods |
| Nuclei scored as transcribing or not | Fiji | fig. S1 |
| Parts of the lab's Illustrator files | Illustrator | Fig. 1A, B, F, Fig. 3B, D, G, fig. S3B |
| Image stacks filtered, cropped or rotated | Fiji | Fig. 2E, Fig. 3D, Fig. 4A, H, Fig. 5B, fig. S3B |
| K10 staining intensities (mean of 2-3 regions per mouse minus the background) | Fiji, GraphPad Prism | Fig. 3D, fig. S3C |

No script here makes two other inputs of `pipeline/derive/`: the polarization index and tracks of the K10MS2 cells (seven tables for Fig. 4B to G,
fig. S4B, F to H) and the nuclei for the EDU columns (for Fig. 4D, Fig. 5D, fig. S4E, F, fig. S5C).

**The cells followed over 24 h** were classified by eye at 0 h. An automatic matcher proposed each link, and the annotator accepted it or clicked
another cell. Tracks that shared a cell were deleted and followed again. The columns are named `blinded_...`, but the annotator was not blinded (Methods).
