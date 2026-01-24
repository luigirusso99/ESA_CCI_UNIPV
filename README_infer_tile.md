# ESA CCI UNIPV – SAR DL Tile Inference & Water Merging

This repository provides the **tile-based inference pipeline** for land cover
mapping using **Sentinel-1 SAR deep learning**, developed within the
**ESA CCI HRLC Phase 2** project.

The pipeline supports:
- SAR inference with VH, VV or VH+VV polarizations
- tile-based inference on large areas
- probabilistic outputs (posteriors)
- deterministic land cover maps (classified)
- optional merging with external **water products**
  - with **seasonality**
  - without **seasonality**

---

## 1. Pipeline Overview

The inference workflow is composed of **two main stages**:

1. **Deep Learning SAR inference**
2. **Optional water merging**

The orchestration is handled by:




# ESA CCI UNIPV – SAR DL Tile Inference & Water Merging

This repository provides the **tile-based inference pipeline** for land cover mapping using **Sentinel-1 SAR deep learning**, developed within the **ESA CCI HRLC Phase 2** project.

The pipeline supports:
- SAR inference with VH, VV or VH+VV polarizations
- tile-based inference on large areas
- probabilistic outputs (posteriors)
- deterministic land cover maps (classified)
- optional merging with external **water products**
  - with **seasonality**
  - without **seasonality**

---

## Pipeline Overview

The inference workflow is composed of **two main stages**:

1. **Deep Learning SAR inference**
2. **Optional water merging**

The orchestration is handled by a CLI Python script.

---

## DL Inference Outputs

After running the deep learning model on each tile, the following outputs are generated:

- **Classified raster**: GeoTIFF with predicted class labels for each pixel.
- **Posterior raster**: GeoTIFF with class probability (per-pixel, per-class).
- **JSON file**: Metadata and summary statistics for the tile.

### Output file structure (per tile)

```
output_dir/
  ├── tile_<TILEID>_classified.tif
  ├── tile_<TILEID>_posteriors.tif
  └── tile_<TILEID>.json
```

---

## Water Merging Logic

The pipeline supports **merging the DL land cover prediction with an external water product** (e.g., CCI Water Bodies, or other seasonal water datasets).

There are two modes:

### 1. With Seasonality

If the external water product contains **multiple seasonal layers** (e.g., monthly or seasonal water presence), the workflow:

- For each pixel, checks if water is present in *any* season (union).
- If water is present in at least one season, the pixel is set to water in the final map.
- Otherwise, the DL-predicted class is kept.

### 2. Without Seasonality

If the water product is a **single-layer** (static) map:

- For each pixel, if water is present, set to water class.
- Otherwise, keep the DL-predicted class.

#### Water class code
- The water class code must match the code used in the DL classification scheme (default: `80`).

---

## Expected Water Input Directory Structure

The water merging expects the following directory structure:

### With seasonality (multiple layers)
```
water_input/
  ├── tile_<TILEID>_season1.tif
  ├── tile_<TILEID>_season2.tif
  └── ...
```
Each raster is a boolean or categorical map (water presence per season).

### Without seasonality (single layer)
```
water_input/
  └── tile_<TILEID>_water.tif
```

---

## Example CLI Command

```bash
python infer_tile.py \
  --input_dir <input_tiles_dir> \
  --output_dir <output_dir> \
  --model_path <trained_model.pth> \
  --water_dir <water_input_dir> \
  --use_seasonal_water \
  --water_class_code 80
```

**Options:**
- `--use_seasonal_water` : enable merging with seasonal water layers
- `--water_class_code` : integer code for water class in output map

---

## Assumptions & Recommended Workflow

- Input tiles must be preprocessed and georeferenced.
- The water product and DL outputs must be in the same projection and tile grid.
- Water merging is optional; if not specified, outputs are pure DL predictions.
- Posterior outputs are useful for uncertainty analysis.

# ESA CCI UNIPV – SAR DL Tile Inference & Water Merging

This repository documents the **tile-based inference and post-processing pipeline** for land cover mapping using **Sentinel‑1 SAR deep learning**, developed in the context of the **ESA CCI HRLC Phase 2** project.

The pipeline combines:
- Deep Learning inference on SAR tiles (VH, VV or VH+VV)
- Probabilistic and deterministic outputs
- Optional fusion with **external water products**
  - **with seasonality**
  - **without seasonality**

The full workflow is orchestrated by a single CLI entry point: `src.infer`.

---

## 1. High-Level Pipeline Overview

The inference workflow consists of **two sequential stages**:

1. **SAR Deep Learning Tile Inference**
2. **Optional Water Merging (post-processing)**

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

Intermediate DL products are automatically handled and removed at the end of the pipeline.

---

## 2. Deep Learning Tile Inference

### 2.1 Inputs

The DL inference stage consumes **pre-computed SAR features** for a single tile.

**Required input:**
- A directory containing SAR feature rasters for one tile:
  ```
  <feature_dir>/
    ├── *.tif   (stacked SAR features)
  ```

All features must:
- be co-registered
- share the same CRS, resolution, and extent
- match the configuration in `configs/inference.yaml`

---

### 2.2 Outputs (DL-only)

For each tile, the DL module produces:

| File | Description |
|-----|-------------|
| `*_classified.tif` | Single-band land cover map (Byte, with NoData) |
| `*_posteriors.tif` | Multi-band posterior probabilities (Byte 1–255) |
| `*_posteriors.json` | Semantic metadata linking bands ↔ classes |

Example output structure:
```
ESA_CCI_PROJECT/
└── output/
    └── static/2021/Amazon/22MCT/S1/
        ├── S1_22MCT_2021_classified.tif
        ├── S1_22MCT_2021_posteriors.tif
        └── S1_22MCT_2021_posteriors.json
```

**Posterior encoding convention:**
- `0`   → NoData  
- `1–255` → probability, mapped internally to `[0,1]`

---

## 3. Water Merging (Post‑Processing)

After DL inference, outputs can be merged with an **external water map** using the rule:

> **Water always wins over other land-cover classes**

This affects:
- the **classified map**
- the **posterior probabilities**
- the **JSON metadata**

The merging behavior is **entirely driven by a JSON configuration file**.

---

## 4. Required Inputs for Water Merging

The merging module expects **four inputs**:

1. DL posteriors (`*_posteriors.tif`)
2. DL classified map (`*_classified.tif`)
3. DL JSON metadata (`*_posteriors.json`)
4. External water raster + merge configuration JSON

All rasters **must be pixel-aligned**.

---

## 5. Merging Modes

### 5.1 Mode A — With Seasonality

Activated when:
```json
"remove_permanent": false
```
(or the key is missing)

**Characteristics:**
- Distinguishes **seasonal** and **permanent** water
- Output posteriors have **one extra band**
- ICE class (input band 11) is moved to the **last band**
- Two water posteriors are injected at configured positions

**Probability logic:**
```
P_non_water = 100 − (P_water_seasonal + P_water_permanent)
```

All non-water probabilities are rescaled to the remaining budget.

**Classified map:**
- Seasonal water → `seasonal.cls_value`
- Permanent water → `permanent.cls_value`

---

### 5.2 Mode B — Without Seasonality

Activated when:
```json
"remove_permanent": true
```

**Characteristics:**
- Single water contribution
- Output posteriors keep the **same number of bands**
- ICE class remains in its original position
- Water overwrites the configured band

**Probability logic:**
```
P_non_water = 100 − P_water
```

**Classified map:**
- Any `water_map > 0` → water class

---

## 6. JSON Metadata Handling

The input JSON provides the semantic mapping:
```json
{
  "channel_num": 11,
  "SAR_class": [ ... ]
}
```

During merging:
- `channel_num` is updated if bands change
- `SAR_class` is reordered or overwritten to remain consistent
- Output JSON is written alongside merged rasters

This guarantees **semantic coherence** between rasters and metadata.

---

## 7. Example CLI Command (Full Pipeline)

Below is a **complete example** showing DL inference + both merging modes.

Paths are shortened for clarity; replace with your local paths.

```bash
python -m src.infer \
  -c configs/inference.yaml \
  --feature-dir ESA_CCI_PROJECT/tiles_io/input/static/2021/Amazon/22MCT/S1/features \
  --polarization VH \
  --checkpoint ESA_CCI_PROJECT/training_checkpoints/checkpoints_VH/amazonia/best_model.pt \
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

---

## 8. Key Assumptions & Notes

- All SAR feature rasters **and** external water maps must be:
  - projected in **UTM coordinates**
  - expressed in the **same CRS**
  - perfectly **co-registered and pixel-aligned**
- Expected raster geometry is:
  - **Raster size:** 10980 × 10980 pixels
  - **Pixel spacing:** 10 m × 10 m (square pixels)
- Posterior rasters must be **Byte‑encoded (1–255)**, with:
  - `0` reserved for NoData
- NoData is always propagated from the **classified map**
- The active water merging mode (seasonal / no‑seasonal) is controlled **only by the JSON merge configuration**
- Intermediate DL products are automatically cleaned at the end of the pipeline

---

## 9. Recommended Workflow

1. Prepare SAR feature directory for one tile  
2. Configure `configs/inference.yaml`  
3. Prepare water map + merge config JSON(s)  
4. Run `python -m src.infer`  
5. Inspect final outputs under `output/`

---

**Maintained by UNIPV – ESA CCI HRLC Phase 2**

**TO BE IMPROVED*