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
│   ├── raw/          # original data from data.gov.il (zipped, unchanged)
│   └── processed/    # clean data, locked test split and results saved by the notebooks
├── notebooks/
│   ├── 01_eda.ipynb              # exploratory data analysis and decisions
│   ├── 02_preprocessing.ipynb    # cleaning, feature engineering, split, baseline
│   ├── 03_classification.ipynb   # 7 classification models, imbalance, tuning, sensitivity checks, final test
│   └── 04_clustering.ipynb       # 4 clustering algorithms + K-Means on PCA, stability check
├── figures/          # all figures produced by the notebooks
└── report/           # final report (PDF, Hebrew)
```

## Pipeline
1. **EDA** – column groups, missing values, target distribution (8 imbalanced levels), leakage
   check, definition of a vehicle model, features vs. target.
2. **Preprocessing** – cleaning (unknown-fuel rows dropped, impossible zeros → missing),
   trim-level features (dictionary, relative-to-model, TF-IDF + SVD), locked test set of 636
   models split by model (`GroupKFold`, group = manufacturer + commercial name).
   Imputation, one-hot encoding and scaling run inside a scikit-learn `Pipeline` fitted on
   train folds only. Leakage: `nikud_betihut` maps one-to-one onto the target and is dropped;
   the 20 driver-assistance (ADAS) columns are used only in a dedicated experiment.
3. **Classification** – Logistic Regression, KNN, Decision Tree, MLP
   (none / SMOTE / ADASYN, tuned), MLP regression (ordinal), Random Forest, XGBoost,
   HistGradientBoosting. Metrics: macro-F1 (main), accuracy, MAE, quadratic weighted kappa;
   confusion matrix and permutation importance. Sensitivity checks: K in KNN, tree depth and
   number of MLP layers.
4. **Clustering** – K-Means, Gaussian Mixture, Agglomerative (Ward), DBSCAN, and K-Means after
   PCA on 20 standardized features of all 100,065 cars. K chosen by elbow + silhouette;
   algorithms compared with silhouette and ARI.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
Run the notebooks in order (01 → 04). Each notebook reads the outputs of the previous one from
`data/processed/` and saves its figures to `figures/`. Every notebook also has an
"Open in Colab" badge; in Colab the setup cell clones this repository.

## Results
| Notebook | Main result |
|---|---|
| 01_eda | 47,830 labeled rows; level 2 = 33.8%, level 8 = 1.6%; decisions saved to `data/processed/eda_decisions.json` |
| 02_preprocessing | 100,065 clean rows; baseline logistic regression macro-F1 0.39 split by model vs. 0.53 with a random split (inflated) |
| 03_classification | Course models plateau at macro-F1 ≈ 0.40; HistGradientBoosting (main model) 0.46 CV / **0.53 on the locked test set** (QWK 0.81, 85% within one level); with ADAS columns 0.73 |
| 04_clustering | 7 segments (K-Means); weak structure (silhouette 0.24); stable across random seeds (ARI 0.99 with `n_init=10`), K=7 and K=8 almost tied; segments explain safety level only partly (ARI 0.03), electric SUVs highest (mean level 4.6) |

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
| Reuven Waltfreid | Data cleaning, trim-level features, baseline model, comparison of split methods |
| Elia Miller | Classifier comparison, network tuning, imbalance methods, clustering, figures |

Most of the work was done jointly: choosing the dataset, research questions, data-quality checks,
experiment design, error analysis, conclusions and the report.
