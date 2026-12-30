# 02 Annotation

What was drawn or marked manually and the napari tools that were used.

| Step | Script | Output |
|---|---|---|
| **Hair follicles** in `hair_follicles/` (step 4 of `revisit_pipeline.py`) | | |
| 1 | `candidates.py` | outlines found in the SHG images |
| 2 | `packet.py` | a small folder with the images to draw on |
| 3 | `draw.py` (manual drawing in napari inside that folder) | the drawings |
| 4 | `merge.py` | `*_follicle_data.npz` of every field and visit |
| **EDU columns** in `column_annotator/` (Fig. 4D, E, G, Fig. 5B, fig. S4E, F) | | |
| 1 | `column_annotator.py` (manual correction in napari) | the corrected column tables of every sample |

The EDUs of Fig. 5D and fig. S5C are not marked manually: `pipeline/derive/common/edu.py` finds them from the nucleus positions.

Two more napari tools are in `03_measurements/`: `ablation_centers/annotate_centers.py` and `polarity_track_annotation/annotate.py`. Polarized and uniform
cells were picked in Fiji with Cell Counter ([all manual annotation](../03_measurements/README.md#manual-annotation)).
