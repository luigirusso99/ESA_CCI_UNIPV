# ESA CCI UNIPV – SAR DL Tile Inference & Water Merging

This repository contains the **tile-based inference pipeline** for land‑cover mapping using **Sentinel‑1 SAR deep learning**, developed within the **ESA CCI HRLC Phase 2** project.

The pipeline enables **large‑scale, reproducible inference** and generation of
final deliverables compliant with ESA CCI production workflows.

---

## Key Capabilities

The framework supports:

- Sentinel‑1 SAR inference with:
  - VH polarization
  - VV polarization
  - VH+VV dual‑pol configuration
- Sliding‑window inference on large tiles
- Generation of:
  - **Classified land‑cover maps**
  - **Per‑class posterior probability maps**
- Optional integration with external **water products**
  - water merging **with seasonality**
  - water merging **without seasonality**

---

## Pipeline Overview

The inference workflow is composed of **two main stages**:

1. **Deep Learning SAR inference**
2. **Optional Water Merging (post‑processing)**

```
SAR features
     ↓
DL inference (tile-based)
     ↓
classified.tif + posteriors.tif + posteriors.json
     ↓
(optional)
Water merging (seasonal / no-seasonal)
     ↓
Final classified + posteriors + updated JSON
```

The full workflow is orchestrated by the CLI entry point:

```
python -m src.infer
```

---

## DL Inference Outputs

After running the deep learning model on each tile, the following outputs are generated:

- **Classified raster** → GeoTIFF with predicted class labels
- **Posterior raster** → GeoTIFF with per‑class probabilities
- **JSON metadata** → semantic description of posterior bands

Example output structure:

```
ESA_CCI_PROJECT/output/
└── static/2021/Amazon/22MCT/S1/
    ├── S1_22MCT_2021_classified.tif
    ├── S1_22MCT_2021_posteriors.tif
    └── S1_22MCT_2021_posteriors.json
```

Posterior encoding convention:

- `0` → NoData
- `1–255` → probability mapped internally to `[0,1]`

---

## Water Merging Logic

The pipeline supports merging the DL prediction with an **external water map**.

> **Water always wins over other land‑cover classes.**

This affects:
- classified raster
- posterior probabilities
- JSON metadata

The behaviour is controlled by a **tile‑specific JSON configuration file**.

---

## Merge Configuration JSON (Critical)

Each tile must provide its own JSON file for merging.

The most important field is:

```
water.image_path
```

This field must contain the **absolute path** to the water raster for that tile.

### Expected JSON structure

```json
{
  "water": {
    "image_path": "/absolute/path/to/water_raster.tif",
    "has_seasonal": true,
    "remove_permanent": true|false,
    "seasonal": {
      "1": <prob_when_water>,
      "0": <prob_when_not_water>,
      "position": <band_index>,
      "cls_value": <class_code>
    },
    "permanent": {
      "1": <prob_when_water>,
      "0": <prob_when_not_water>,
      "position": <band_index>,
      "cls_value": <class_code>
    }
  }
}
```


Seasonality and non‑seasonality configs share the same overall structure, but they differ in **two key flags that control the merging behaviour**:

- `has_seasonal` → indicates that the water raster contains seasonal information.
- `remove_permanent` → activates the *no‑seasonality* workflow when set to `true`.

### Seasonality merge_config (seasonal + permanent water)
Typical configuration example:

```json
{
  "water": {
    "image_path": "/absolute/path/to/<TILE>_seasonal_water_map.tif",
    "has_seasonal": true,
    "seasonal": { ... },
    "permanent": { ... }
  }
}
```

Characteristics:
- Uses **seasonal + permanent** water information
- `remove_permanent` is **absent or false**
- Two water contributions are injected into the posteriors

### No‑seasonality merge_config (single water layer)
Typical configuration example:

```json
{
  "water": {
    "image_path": "/absolute/path/to/<TILE>_water_map.tif",
    "has_seasonal": true,
    "remove_permanent": true,
    "seasonal": { ... },
    "permanent": { ... }
  }
}
```

Characteristics:
- Activates the **no‑seasonality workflow**
- Permanent water is removed from the pipeline
- Only a single water contribution is injected into the posteriors

⚠️ Important: each tile must provide its own merge JSON and the field `water.image_path` must point to the **exact raster of that tile**.

---

## Example CLI Command (Full Pipeline)

Below is the **official command** to run inference on a single tile.

```bash
python -m src.infer \
  -c configs/inference.yaml \
  --feature-dir ESA_CCI_PROJECT/tiles_io/input/static/2021/Amazon/22MCT/S1/features \
  --polarization VH \
  --checkpoint ESA_CCI_PROJECT/training_checkpoints/amazonia/best_model.pt \
  --output-base-dir ESA_CCI_PROJECT/tiles_io/output \
  --type static \
  --year 2021 \
  --area Amazon \
  --tile 22MCT \
  --source S1 \
  --run-seasonality \
  --run-no-seasonality \
  --seasonality-config ESA_CCI_PROJECT/tiles_io/input/static/2021/Amazon/22MCT/S1/water_extractor_RF/water_seasonality_input/merge_config.json \
  --no-seasonality-config ESA_CCI_PROJECT/tiles_io/input/static/2021/Amazon/22MCT/S1/water_extractor_RF/water_no_seasonality_input/merge_config_no_seasonality.json
```

### Expected structure of merge_config JSON files

The CLI command expects the two configuration files to have the following structure.

#### Example for `--no-seasonality-config`

```json
{
  "water": {
    "image_path": "ESA_CCI_PROJECT/tiles_io/input/static/2021/Amazon/22MCT/S1/water_extractor_RF/water_seasonality_input/22MCT_seasonal_water_map_clean_1.tif",
    "has_seasonal": true,
    "seasonal": {
      "1": 70,
      "0": 5,
      "position": 10,
      "cls_value": 14
    },
    "permanent": {
      "1": 70,
      "0": 5,
      "position": 11,
      "cls_value": 15
    }
  }
}
```

#### Example for `--seasonality-config`

```json
{
  "water": {
    "image_path": "ESA_CCI_PROJECT/tiles_io/input/static/2021/Amazon/22MCT/S1/water_extractor_RF/water_no_seasonality_input/22MCT_seasonal_water_map_clean_1.tif",
    "has_seasonal": true,
    "remove_permanent": true,
    "seasonal": {
      "1": 70,
      "0": 5,
      "position": 10,
      "cls_value": 15
    },
    "permanent": {
      "1": 0,
      "0": 0,
      "position": 11,
      "cls_value": 15
    }
  }
}
```

---

## Key Assumptions

All SAR features and water maps must be:

- UTM projected
- perfectly pixel‑aligned
- 10 m spatial resolution
- tile size **10980 × 10980 pixels**

NoData propagation rules:
- NoData originates from SAR features
- propagated to classified + posterior outputs

---

## Recommended Workflow

1. Prepare SAR feature directory for a tile
2. Prepare water raster + merge JSON(s)
3. Configure `configs/inference.yaml` identifiers before running inference. Even if most parameters can be overridden via CLI, the following fields inside `output.identifiers` must always be set consistently with the tile you are going to process:

```yaml
output:
  base_dir: path/to/base_dir_output
  identifiers:
    type: static            # static | historical
    year: 2024              # 2015 | 2019 | 2024 | ...
    area: Amazon            # Africa | Amazon | Siberia
    tile: 22KCB
    source: S1              # S1 | ENVISAT | ERS
```

These identifiers define the output folder structure and must be filled correctly before launching the inference command.
4. Run the **official command** (see example above)
5. Inspect outputs under `output/`

---