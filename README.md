# Israel Vehicle Safety – Machine Learning Project

Course project – *Advanced Topics in Machine Learning / Data Mining 2026*, Ariel University.

## Goal
Analyze vehicle models registered in Israel (Ministry of Transport, WLTP vehicle-model dataset)
to **classify vehicle safety level** from technical attributes, and to discover natural
groupings of vehicle models with unsupervised learning.

**Research question:** how well can the Ministry of Transport *safety-equipment level* (1–8) of a
vehicle model be predicted from its basic technical and commercial specification, and which
natural market segments exist?

- Target: `ramat_eivzur_betihuty` (8 ordered, imbalanced classes; 47,830 labeled rows).
- Main metric: macro-F1.

## Dataset
- Dataset name (data.gov.il): **תוצרים ודגמים של כלי רכב פרטי ומסחרי (WLTP)** – Manufacturers and models of private and commercial vehicles (WLTP)
- Source: [data.gov.il – degem-rechev-wltp](https://data.gov.il/he/datasets/ministry_of_transport/degem-rechev-wltp/142afde2-6228-49f9-8a29-9b6c3a0cbe40)
- Publisher: Israel Ministry of Transport
- Raw file location: `data/raw/` (see `data/README.md`)

## Project structure
```
Israel-vehicle-safety-ml/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/          # original CSV from data.gov.il (unchanged)
│   └── processed/    # cleaned data produced by the notebooks
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_classification.ipynb      # >= 5 classification models
│   ├── 04_clustering.ipynb          # >= 3 clustering models
│   └── 05_anomaly_detection.ipynb   # optional
├── figures/          # all figures used in the report
└── reports/          # project proposal and final write-up (PDF)
```

## Pipeline
1. **EDA** – data types, missing values, duplicates, target distribution, visualizations.
2. **Preprocessing** – split by vehicle model first (`GroupKFold`, group = manufacturer +
   commercial name, so no model appears in both train and test), then imputation, one-hot
   encoding and scaling inside a scikit-learn `Pipeline` (fitted on train only). Leakage:
   `nikud_betihut` maps one-to-one onto the target and is dropped; the 20 driver-assistance
   (ADAS) columns are used only in a dedicated experiment.
3. **Classification** – at least 5 models (e.g., Logistic Regression, Decision Tree,
   Random Forest, KNN, XGBoost, MLP), class-imbalance handling, hyper-parameter tuning,
   evaluation with Precision / Recall / macro-F1 and confusion matrices.
4. **Clustering** – at least 3 models (K-Means, Agglomerative/Ward, DBSCAN or GMM),
   choosing k with the elbow and silhouette methods, PCA / t-SNE visualization.
5. **Anomaly detection (optional)** – Isolation Forest, LOF.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
Run the notebooks in order (01 → 05). Each notebook saves its figures to `figures/`.

## Status
| Notebook | Status |
|---|---|
| 01_eda | done – decisions saved to `data/processed/eda_decisions.json` |
| 02_preprocessing | done – clean data `data/processed/vehicles_clean.zip`, locked test split `split.json`, baseline macro-F1 0.39 (logistic regression, GroupKFold); trim-level features (dictionary, relative-to-model, TF-IDF) in `feature_sets.json` |
| 03_classification | done – 5 course models (LR, SVM, KNN, decision tree, MLP; SMOTE/ADASYN) plateau at macro-F1 ≈ 0.40; tree ensembles (RF, XGBoost, HistGradientBoosting) reach 0.46. Main model: HistGradientBoosting (class weights): 0.46 CV / 0.53 locked test; ADAS ceiling 0.73 |
| 04_clustering | done – K-Means, Gaussian Mixture, Agglomerative (Ward), DBSCAN on all 100,065 cars; K chosen by elbow + silhouette, compared with silhouette and ARI; market is mostly a continuum, clusters explain safety level only partly (electric SUVs highest) |
| 05_anomaly_detection | optional |

## GenAI usage
Following the course rules, every code segment written or edited with a GenAI tool is
wrapped with comments:
```
### CODE BY CLAUDE (GenAI) ###
...
### END CODE BY CLAUDE ###
```

## Team
| Name | Contribution |
|------|--------------|
| Reuven Waltfreid | |
| Elia Miller | |
