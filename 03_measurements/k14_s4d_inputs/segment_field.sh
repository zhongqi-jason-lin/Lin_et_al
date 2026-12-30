#!/bin/bash
# Step A: the field of a K14MS2 mouse through phase 1 of the image pipeline: assembly, segmentation, collagen
# surface and flattening, segmentation of the flattened stack, site calls. Needs a GPU, 15 to 40 min, 48 GB.
#   segment_field.sh <mouse> <out>          <mouse> = 1 | 2 | 3 (the number of the K14MS2 mouse)
# LIN_DATA_ROOT = the data root. CELLPOSE_MODEL = the Cellpose-SAM model file. K14_RAW = the folder of the raw stacks relative to the
# data root with one .tif per mouse. Writes <out>/seg/<field>/0h/<stack>.tif (a copy of it) and <out>/seg/<field>/hpc_analysis/.
set -euo pipefail
: "${LIN_DATA_ROOT:?set LIN_DATA_ROOT}" "${CELLPOSE_MODEL:?set CELLPOSE_MODEL}"
case "${1:-}" in
  1|2|3) ;;
  *) echo "usage: segment_field.sh <1|2|3> <out>"; exit 2 ;;
esac
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PIPELINE=$REPO/01_image_processing/revisit_pipeline.py
MOUSE=$(python -B "$REPO/code/lab_names.py" K14MS2 "$1" id)                # the names in the lab's files
FIELD=$(python -B "$REPO/code/lab_names.py" K14MS2 "$1" field)
VISIT=$(python -B "$REPO/code/lab_names.py" "K14MS2 raw visit")
RUN=${2:?give the output folder}/seg/$FIELD
mkdir -p "$RUN/0h"
cp "$LIN_DATA_ROOT/${K14_RAW:-working_files/k14_census/raw}/$MOUSE/$VISIT/"*.tif "$RUN/0h/"
python -B "$PIPELINE" --root_dir "$RUN" --output_dir "$RUN/hpc_analysis" --phase 1 --steps 1 2 3 --timepoints 0h --all_timepoints 0h \
    --overwrite --reporter transcription --animal_name "$FIELD" --model_dir "$CELLPOSE_MODEL"
