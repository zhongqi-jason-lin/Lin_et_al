# Multiscale coordination of transcript dynamics defines skin stem cell differentiation

Code for the analyses, figures and movies of Lin et al. (currently under review).

## Workflow

<img src="docs/workflow.png" width="832" alt="Workflow in five steps: 1. microscope images; 2. nucleus segmentation and transcription site identification; 3. alignment and tracking of the same tissue region over time; 4. measurements (transcription sites, polarization index, layers, thickness and cell density, EDUs and nucleus stacking, distance profile); 5. figures and statistics. Manual annotation and feature matching cover steps 2 to 4.">

<table>
<thead>
<tr><th width="250">Step</th><th>Task</th><th>Code</th></tr>
</thead>
<tbody valign="top">
<tr><td rowspan="2"><b>1. Microscope images</b><br><sub><a href="01_image_processing"><code>01_image_processing/</code></a></sub></td><td>Image stacks</td><td><a href="01_image_processing/timelapse_pipeline.py"><code>timelapse_pipeline.py</code></a> (time-lapse movies)<br><a href="01_image_processing/revisit_pipeline.py"><code>revisit_pipeline.py</code></a> (revisit snapshots)</td></tr>
<tr><td>Order of the channels</td><td><a href="01_image_processing/channel_validation.py"><code>channel_validation.py</code></a></td></tr>
</tbody>
<tbody valign="top">
<tr><td rowspan="6"><b>2. Nucleus segmentation and transcription site identification</b><br><sub><a href="01_image_processing"><code>01_image_processing/</code></a><br><a href="02_annotation"><code>02_annotation/</code></a><br><a href="03_measurements"><code>03_measurements/</code></a></sub></td><td>Collagen surface</td><td><a href="01_image_processing/collagen_surface.py"><code>collagen_surface.py</code></a></td></tr>
<tr><td>Nuclei in 3D</td><td><a href="01_image_processing/nuclei.py"><code>nuclei.py</code></a></td></tr>
<tr><td>Transcription sites</td><td><a href="01_image_processing/timelapse_pipeline.py"><code>timelapse_pipeline.py</code></a> (script step 6)<br><a href="01_image_processing/revisit_pipeline.py"><code>revisit_pipeline.py</code></a> (script step 3)</td></tr>
<tr><td>Nuclei kept by size and position</td><td><a href="01_image_processing/timelapse_pipeline.py"><code>timelapse_pipeline.py</code></a> (script step 5)<br><a href="01_image_processing/revisit_pipeline.py"><code>revisit_pipeline.py</code></a> (script step 7)</td></tr>
<tr><td>Hair follicles left out</td><td><a href="02_annotation/hair_follicles"><code>hair_follicles/</code></a></td></tr>
<tr><td>Nuclei and sites against manual annotation</td><td><a href="03_measurements/manual_vs_detector_benchmark"><code>manual_vs_detector_benchmark/</code></a><br><a href="figures/S1/">fig. S1</a></td></tr>
</tbody>
<tbody valign="top">
<tr><td rowspan="3"><b>3. Alignment and tracking</b><br><sub><a href="01_image_processing"><code>01_image_processing/</code></a><br><a href="03_measurements"><code>03_measurements/</code></a></sub></td><td>Cells tracked in time-lapse movies</td><td><a href="01_image_processing/timelapse_pipeline.py"><code>timelapse_pipeline.py</code></a> (script step 4)</td></tr>
<tr><td>Revisit alignment</td><td><a href="01_image_processing/registration_refinement.py"><code>registration_refinement.py</code></a></td></tr>
<tr><td>Same-cell tracking across 12-h revisits</td><td><a href="03_measurements/polarity_track_annotation"><code>polarity_track_annotation/</code></a></td></tr>
</tbody>
<tbody valign="top">
<tr><td rowspan="5"><b>4. Measurements</b><br><sub><a href="03_measurements"><code>03_measurements/</code></a><br><a href="pipeline/derive"><code>pipeline/derive/</code></a></sub></td><td>Transcription sites: bursts and modalities</td><td><a href="pipeline/derive/common/timelapse.py"><code>timelapse.py</code></a></td></tr>
<tr><td>Polarization index</td><td><a href="03_measurements/common/perinuclear_polarization"><code>perinuclear_polarization/</code></a> (transcript)<br><a href="03_measurements/k10mng_protein_polarization"><code>k10mng_protein_polarization/</code></a> (protein)</td></tr>
<tr><td>Layers, thickness and cell density</td><td><a href="pipeline/derive/Fig3/bcef_hras_tables.py"><code>bcef_hras_tables.py</code></a><br><a href="03_measurements/ecad_tables"><code>ecad_tables/</code></a></td></tr>
<tr><td>EDUs and nucleus stacking</td><td><a href="pipeline/derive/common/edu.py"><code>edu.py</code></a><br><a href="03_measurements/nucleus_stacking"><code>nucleus_stacking/</code></a></td></tr>
<tr><td>Distance profile</td><td><a href="03_measurements/ablation_centers"><code>ablation_centers/</code></a><br><a href="pipeline/derive/common/ablation.py"><code>ablation.py</code></a></td></tr>
</tbody>
<tbody valign="top">
<tr><td rowspan="2"><b>5. Figures and statistics</b><br><sub><a href="pipeline/derive"><code>pipeline/derive/</code></a><br><a href="figures"><code>figures/</code></a></sub></td><td>Values of Data S1 to S10</td><td><a href="pipeline/derive"><code>pipeline/derive/</code></a></td></tr>
<tr><td>Plots and P values</td><td><a href="figures"><code>figures/</code></a><br><a href="tests"><code>tests/</code></a></td></tr>
</tbody>
</table>

The plots and P values need only Data S1 to S10. The steps before them need images, tables, manual annotations and the trained Cellpose
model, which are available on request from the corresponding authors Valentina Greco and Melike Lakadamyali.
The script steps are explained in [`01_image_processing/`](01_image_processing).

## Figures and movies

| Main figures | Supplementary figures | Movies |
|---|---|---|
| [Figure 1](figures/Fig1/) | [Figure S1](figures/S1/) | [Movie S1](movies/Movie_1/) |
| [Figure 2](figures/Fig2/) | [Figure S2](figures/S2/) | [Movie S2](movies/Movie_2/) |
| [Figure 3](figures/Fig3/) | [Figure S3](figures/S3/) | [Movie S3](movies/Movie_3/) |
| [Figure 4](figures/Fig4/) | [Figure S4](figures/S4/) | [Movie S4](movies/Movie_4/) |
| [Figure 5](figures/Fig5/) | [Figure S5](figures/S5/) | [Movie S5](movies/Movie_5/) |
| [Figure 6](figures/Fig6/) | | |

## Redraw a figure

Put the paper's Data S1 to S10 (Excel) into one folder (`<data files>`). Then run from the repository root:

```
conda env create -f environment.lock.yml  # Linux, about 4 min. On a Mac or Windows: environment.yml
conda activate lin-etal-figures
conda install -c conda-forge mscorefonts
export LIN_FONT_DIR="$CONDA_PREFIX/fonts"

python -B figures/S2/code/s2.py <data files> out/S2  # about 2 min. This page needs no image
python -B -m pytest -p no:cacheprovider tests --data-s <data files>  # about 10 min. Tests the P values and the pages of figs. S1 and S2
```

## More

- [Method correspondence](docs/METHODS_TO_CODE.md)
- [Statistical tests](docs/P_VALUES.md)

**License:** MIT ([`LICENSE`](LICENSE)).
