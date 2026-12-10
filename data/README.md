# Data

Download the dataset from data.gov.il and save it in `data/raw/`:

https://data.gov.il/he/datasets/ministry_of_transport/degem-rechev-wltp/142afde2-6228-49f9-8a29-9b6c3a0cbe40

File: `data/raw/vehicles_wltp.zip` (zipped CSV, read directly by pandas; the unzipped CSV is git-ignored) – pipe-separated (`sep='|'`), UTF-8, 102,478 rows x 94 columns.
Target: `ramat_eivzur_betihuty` (safety-equipment level 1–8, available for 47,830 rows).
Leakage: `nikud_betihut` (safety score) maps one-to-one onto the target and must be dropped.

Column names in the original file are Hebrew transliterations. A readable column dictionary
should be added here once the data is explored in `01_eda.ipynb`.
