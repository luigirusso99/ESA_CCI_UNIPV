#!/bin/bash

# First time only: chmod +x scripts/run_inference_2019_amazon.sh
# How to launch: from the project root (ESA_CCI_UNIPV), type: bash scripts/run_inference_2019_amazon.sh

source ~/miniconda3/etc/profile.d/conda.sh

# Automatically select conda environment (torch or torch-gpu)
if conda env list | grep -q "^torch-gpu "; then
    echo "Activating environment: torch-gpu"
    conda activate torch-gpu
elif conda env list | grep -q "^torch "; then
    echo "Activating environment: torch"
    conda activate torch
else
    echo "No suitable conda environment found (torch / torch-gpu)."
    exit 1
fi

TILES=("18MYS" "20NQJ")

for TILE in "${TILES[@]}"; do
    echo "======================================"
    echo "Running inference for tile: $TILE"
    echo "======================================"

    python -m src.infer \
        -c configs/inference.yaml \
        --feature-dir /home/silvia/Desktop/GIGI/ESA_CCI_PROJECT/tiles_io_egeos/input/static/2019/Amazon/${TILE}/S1/features \
        --polarization VH \
        --checkpoint /home/silvia/Desktop/GIGI/ESA_CCI_PROJECT/training_checkpoints_cls_whts_and_sampler_jstars_and_50_tiles_merged/amazonia/best_model.pt \
        --output-base-dir /home/silvia/Desktop/GIGI/ESA_CCI_PROJECT/tiles_io_egeos/output \
        --type static \
        --year 2019 \
        --area Amazon \
        --tile ${TILE} \
        --source S1 \
        --run-seasonality \
        --seasonality-config /home/silvia/Desktop/GIGI/ESA_CCI_PROJECT/tiles_io_egeos/input/static/2019/Amazon/${TILE}/S1/water_extractor_RF/water_seasonality_input/merge_config.json \
    || {
        echo "Tile $TILE failed. Continuing..."
        continue
    }

done