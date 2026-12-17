# Data

Download the dataset from data.gov.il and save it in `data/raw/`:

https://data.gov.il/he/datasets/ministry_of_transport/degem-rechev-wltp/142afde2-6228-49f9-8a29-9b6c3a0cbe40

File: `data/raw/vehicles_wltp.zip` (zipped CSV, read directly by pandas; the unzipped CSV is git-ignored) – pipe-separated (`sep='|'`), UTF-8, 102,478 rows x 94 columns.
Target: `ramat_eivzur_betihuty` (safety-equipment level 1–8, available for 47,830 rows).
Leakage: `nikud_betihut` (safety score) maps one-to-one onto the target and must be dropped.

Column names in the original file are Hebrew transliterations. `01_eda.ipynb` sorts the 94
columns into groups (identifiers, technical numeric, technical categorical, basic equipment,
ADAS, leakage, target) and saves them to `processed/eda_decisions.json`.

`processed/` holds the outputs of the notebooks: the clean table (`vehicles_clean.zip`), the
locked test split (`split.json`), feature definitions (`feature_sets.json`) and result tables.
