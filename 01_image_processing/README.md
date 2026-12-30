# 01 Image processing

From the two-photon stacks to one table of nuclei per field and visit. `timelapse_pipeline.py` is for the 5-min time-lapse movies
and `revisit_pipeline.py` is for revisit snapshots. Only the segmentation (phase 1) needs a GPU.

## Steps

### Time-lapse movies

| Step | What it does | Script | Output |
|---|---|---|---|
| **Phase 1** | | `timelapse_pipeline.py` | |
| 1 | joins the acquisitions and downsamples to 0.27 µm per pixel | | movie |
| 2 | segments the nuclei of every frame on the raw and on the flattened movie | `nuclei.py` | nucleus masks |
| 3 | finds the collagen surface of every frame, flattens the frame and corrects the drift in z | `collagen_surface.py`, `stack.py`,<br>`channel_validation.py` | flattened movie |
| **Phase 2** | | `timelapse_pipeline.py` | |
| 3 | corrects the lateral drift and crops to the region all frames share | | drift-corrected movie and masks |
| 4 | follows the nuclei from frame to frame | | `_tracks.csv` |
| 5 | keeps the nuclei of 50-500 µm³ above the collagen that are seen whole in every frame | | `_roi_stats_filtered.csv`,<br>`_cell_depths.csv` |
| 6 | calls the transcription site of every kept nucleus in every frame | `label_voxels.py` | `_foci_per_frame.csv` |
| 7 | the intensity of the sites over time, the bursts and the off periods | | `_foci_intensity_matrix.csv`,<br>`_burst_parameters.csv`,<br>`_off_periods.csv` |

### Revisit snapshots

| Step | What it does | Script | Output |
|---|---|---|---|
| **Phase 1** (once per visit) | | `revisit_pipeline.py` | |
| 1 | finds the fields and assembles their stacks | `region_discovery.py` (ablation regions) | 3-channel stack per field and visit |
| 2 | segments the nuclei in 3D on the raw and on the flattened stack | `nuclei.py` (Cellpose-SAM with the custom model) | nucleus masks |
| 3 | finds the collagen surface, flattens the stack, measures the nuclei and calls the transcription sites | `collagen_surface.py`, `stack.py`,<br>`channel_validation.py`, `nuclei.py`,<br>`label_voxels.py` | flattened stack and table of all nuclei |
| **Phase 2** (once per mouse) | | `revisit_pipeline.py` | |
| 4 | loads the manually drawn hair follicle outlines (`02_annotation/`) | | |
| 5 | registers the visits to the first one | `registration_refinement.py` | transforms between visits |
| 6 | crops to the region all visits share | `wedgefree.py` | registered stacks and masks |
| 7 | keeps the interfollicular nuclei of 50-500 µm³ above the collagen | `cell_stats/` | table of the kept nuclei |

## Run
Run from the repository root in the `cellpose` environment (`requirements.txt`). `<mouse>` is a mouse's imaging folder with one folder per visit.

```
python 01_image_processing/timelapse_pipeline.py --root_dir <mouse> --phase 1 --model_dir <model>
python 01_image_processing/timelapse_pipeline.py --root_dir <mouse> --phase 2
python 01_image_processing/revisit_pipeline.py --root_dir <mouse> --phase 1 --timepoints 0h 12h 24h --model_dir <model>
# draw the hair follicles of every field and visit (02_annotation/README.md)
python 01_image_processing/revisit_pipeline.py --root_dir <mouse> --phase 2 --timepoints 0h 12h 24h
```

- **Settings:** all mice ran with the settings in the scripts. `run_settings/by_hand.json` lists the few fields and visits with a setting given manually.
- **All visits of a mouse:** step 6 crops a field to the region that all its visits share. Several mice were also imaged at visits that the paper does not
  show, so their fields are smaller than the shown visits alone would give. A rerun needs all visits.
- **Images of your own:** set `LIN_LAB_NAMES=none`. `--reporter` says what the reporter shows: `transcription` (MS2/MCP) or `protein`.
- **Model:** Cellpose-SAM (Cellpose 4.0.8) trained in the Cellpose graphical interface on manually corrected masks of side-view (xz) slices of the epidermis.
  There is no training script.
