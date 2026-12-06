# Assignment 4 · Queens training pipeline

This folder contains the supported-Queens A4 implementation. The input data and derived tables are local and ignored by Git; the code verifies downloaded inputs against pinned SHA-256 fingerprints before processing them.

## Rebuild the labeled table

From this directory, install the pinned dependencies, run focused checks, then rebuild:

```powershell
py -3.14 -m pip install -r requirements.txt
py -3.14 -m unittest discover -s tests -v
py -3.14 -m queens_pipeline.pipeline
```

The pipeline downloads any missing official inputs into `data/raw/` and writes the labeled event table and a JSON count report under `data/processed/`. Use `--no-download` to require existing source files. A source checksum mismatch fails with an explicit error; update the pinned fingerprint only after reviewing a deliberate source revision.

After the pipeline tests and data checks pass, run the five saved experiment configs and then explain the selected model:

```powershell
py -3.14 -m queens_pipeline.experiments
py -3.14 -m queens_pipeline.explain
```

Each config's result is saved beside it under `experiments/configs/`. The experiment runner uses February–June as expanding validation months, with January as the initial training window; tuning stays inside each training prefix. It selects by mean development Brier score, fits on January–June, evaluates the selected model on July–December, and writes model, metadata, one feature-parity example, and the final result under `artifacts/` and `experiments/`.

## Inputs and processing

- [2024 Queens annual sales workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2024/2024_queens.xlsx)
- [2025 Queens annual sales workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2025/2025_queens.xlsx)
- [NYC PLUTO 24v2 CSV archive](https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/pluto/nyc_pluto_24v2_csv.zip)

The sales workbooks have a six-row preamble; the header is read from row 7. The pipeline keeps Queens records in building-class categories `01`–`03` with recorded price of at least `$10,000`, removes exact duplicate source rows, then groups by BBL and sale date. It sums distinct qualifying sale prices into one event and joins each event to its PLUTO lot by borough, block, and lot. Only a matched five-digit PLUTO ZIP is retained.

Only 2025 events are labeled. Each event compares its summed price with eligible same-ZIP events in `[sale date - 12 months, sale date)`. Events with fewer than 20 comparables are omitted; a price strictly above the median is label `1`, otherwise `0`. 2024 eligible events supply the earlier comparison history.

`queens_pipeline/features.py` is the reusable prediction-time feature module. It returns ZIP, PLUTO building class, lot area, building area, floors, residential units, and building age; PLUTO `YearBuilt` of zero or missing produces a missing age. Sale price and comparison-derived columns are not model features.

The JSON checks report event counts separately from the distinct qualifying price records represented by aggregated events. This distinction is required to explain reference-count differences caused by the confirmed same-BBL/date aggregation. No model is trained unless the pipeline checkpoint and checks have completed.
