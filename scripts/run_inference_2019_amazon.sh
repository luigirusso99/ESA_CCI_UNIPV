#!/bin/bash

# First time only: chmod +x scripts/run_inference_2019_amazon.sh

source ~/miniconda3/etc/profile.d/conda.sh
conda activate torch

TILES=("18MYS" "19LEL")

for TILE in "${TILES[@]}"; do
    echo "======================================"
    echo "Running inference for tile: $TILE"
    echo "======================================"

    python -m src.infer \
        -c configs/inference.yaml \
        --feature-dir /Users/luigi/Downloads/input_features_ESA_CCI/static/2019/Amazon/${TILE}/S1/features \
        --polarization VH \
        --checkpoint /Users/luigi/Downloads/ESA_CCI_WEIGHTS_GIGI/amazon/best_model.pt \
        --output-base-dir /Users/luigi/Downloads/output \
        --type static \
        --year 2019 \
        --area Amazon \
        --tile ${TILE} \
        --source S1 \
        --run-seasonality \
        --seasonality-config /Users/luigi/Downloads/input_features_ESA_CCI/static/2019/Amazon/${TILE}/S1/water_extractor_RF/water_seasonality_input/merge_config.json \
    || {
        echo "Tile $TILE failed. Continuing..."
        continue
    }

done