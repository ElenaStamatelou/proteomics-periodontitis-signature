# Proteomics-based Periodontitis Classification Pipeline

A machine learning pipeline for binary classification of periodontitis subtypes using Olink proximity extension assay (PEA) proteomics data. The pipeline performs repeated stratified nested cross-validation with Boruta feature selection, stability-based consensus feature identification, and SHAP-based interpretability analysis.

---

## Algorithm Architecture

```
+---------------------------------------------------------------+
|  STEP 1 -- PREPROCESSING                                      |
|                                                               |
|  Raw Olink Excel files (inflammatory + immuno-oncology)       |
|       |                                                       |
|       v                                                       |
|  read_inflammatory_data() / read_immunooncology_data()        |
|       |                                                       |
|       v                                                       |
|  identify_protein_sets()                                      |
|    -> common proteins (present in both panels)                |
|    -> unique proteins (per panel)                             |
|       |                                                       |
|       v                                                       |
|  process_proteins()                                           |
|    -> for common proteins: keep panel with lower              |
|       missing frequency; all proteins retained                |
|       |                                                       |
|       v                                                       |
|  merge_unique_common() + merge_with_target()                  |
|    -> all_proteins.csv  (samples x proteins + targets)        |
+---------------------------------------------------------------+
                           |
                           v
+---------------------------------------------------------------+
|  STEP 2 -- NESTED CROSS-VALIDATION                            |
|  (repeated independently for each prediction task)            |
|                                                               |
|  input_data_config()  ->  filter samples & encode target      |
|       |                                                       |
|       v                                                       |
|  Outer loop: 20 repeats x 4-5 stratified folds                |
|    |                                                          |
|    +-- Inner loop: 3-4 folds                                  |
|          |-- Boruta feature selection                         |
|          +-- Hyperparameter tuning                            |
|               (Logistic Regression / Random Forest / XGBoost) |
|       |                                                       |
|       v                                                       |
|  Consensus feature selection                                  |
|    -> stability threshold (Meinshausen & Buhlmann 2010)       |
|    -> features selected in >= threshold% of outer folds       |
|       |                                                       |
|       v                                                       |
|  Final hyperparameter selection (majority vote)               |
|       |                                                       |
|       v                                                       |
|  SHAP analysis on consensus features                          |
|       |                                                       |
|       v                                                       |
|  Results/  <-  Excel (metrics) + PNG (SHAP plots)             |
+---------------------------------------------------------------+
                           |
                           v
+---------------------------------------------------------------+
|  STEP 3 -- POSTPROCESSING                                     |
|                                                               |
|  Non-parametric statistical tests                             |
|    |-- 2 groups  ->  Mann-Whitney U                           |
|    +-- 3 groups  ->  Kruskal-Wallis                           |
|                       Jonckheere-Terpstra (trend)             |
|                       Spearman correlation (trend)            |
|       |                                                       |
|       v                                                       |
|  Confounder analysis (per stable protein from Step 2)         |
|    -> OLS regression with backward elimination                |
|       or univariate selection + multivariable regression      |
|       (choice based on n/10 sample size rule)                 |
+---------------------------------------------------------------+
```

### Prediction tasks

| Task | Comparison | Samples |
|------|-----------|---------|
| `PerioNoperio` | Periodontitis vs. no periodontitis | all |
| `ControlGeneral` | Generalized periodontitis vs. control | exclude localized |
| `ControlLocal` | Localized periodontitis vs. control | exclude generalized |
| `LocalGeneral` | Generalized vs. localized periodontitis | exclude control |

---

## Repository structure

```
published/
├── main.py                          # pipeline entry point
├── preprocessing_postprocessing.py  # Steps 1 & 3 functions
├── nestedCV.py                      # Step 2 ML pipeline
├── requirements.txt                 # Python dependencies
├── Results/                         # auto-created on first run
│   ├── PerioNoperio/
│   │   ├── PerioNoperio_nestedCV_results.xlsx
│   │   ├── PerioNoperio_shap_analysis.xlsx
│   │   ├── PerioNoperio_LR_shap_.png
│   │   ├── PerioNoperio_RF_shap_.png
│   │   ├── PerioNoperio_XGB_shap_.png
│   │   ├── PerioNoperio_stable_proteins_stats.xlsx
│   │   ├── PerioNoperio_stable_proteins_boxplots.png
│   │   └── PerioNoperio_trend_boxplots.png
│   ├── ControlGeneral/
│   ├── ControlLocal/
│   └── LocalGeneral/
└── README.md
```

---

## Installation

```bash
git clone <repository-url>
cd proteomics-periodontitis-signature
pip install -r requirements.txt
```

Python ≥ 3.9 required.

---

## Usage

### Option A — Full pipeline with Olink data

If you have the same Olink panel Excel files, edit the file paths at the top of `main.py` and run:

```bash
python3 main.py
```

The five paths to configure:

```python
FILE_INFL       = 'Data/PACMEL_inflammatory/Data_PACMEL_Olink_Proteomics_comma_wo_MUMC.xlsx'
FILE_ONC        = 'Data/Immuno_oncology/BL_Am_apr2024_NPX_spoelvocht with corresponding ID.xlsx'
FILE_TARGET     = 'Data/PACMEL_inflammatory/perio_clinical_data.csv'
FILE_CONFOUNDER = 'Data/PACMEL_inflammatory/SPSS_PACMEL_proteomics_wo_axium_shortened_23-6.csv'
OUTPUT_CSV      = 'Data/all_proteins.csv'
```

#### `FILE_INFL` — Inflammatory Olink panel (Excel)

Standard Olink Explore wide-format export. The reader skips the first 3 header rows and expects:
- One row per sample, one column per protein (NPX values)
- A column named `Assay` used as the sample identifier (`CorrespondingID`)
- Columns `Plate ID`, `QC Warning`, `QC Deviation from median` (two of these)
- The **last 4 rows** contain per-protein metadata: `Missing Data freq.` and `LOD`

#### `FILE_ONC` — Immuno-oncology Olink panel (Excel)

Standard Olink Explore **long-format** export. Required columns:

| Column | Description |
|--------|-------------|
| `CorrespondingID` | Sample identifier |
| `Assay` | Protein name |
| `NPX` | Normalised protein expression value |
| `MissingFreq` | Per-protein missing frequency |
| `PlateLOD` | Plate limit of detection |
| `QC_Warning` | Sample-level QC flag |
| `QC Deviation Inc Ctrl` | QC deviation — incubation control |
| `QC Deviation Det Ctrl` | QC deviation — detection control |

The file is pivoted internally to wide format (samples × proteins).

#### `FILE_TARGET` — Clinical target labels (CSV)

One row per sample. Required columns:

| Column | Description |
|--------|-------------|
| `OlinkCODE` | Sample identifier matching `CorrespondingID` in the Olink files |
| `Control_0_perio_1` | Binary label: 0 = no periodontitis, 1 = periodontitis |
| `Control_0_locperio_1_genperio_2` | Ordinal label: 0 = control, 1 = localized, 2 = generalized |

#### `FILE_CONFOUNDER` — Confounder variables (CSV)

One row per sample, with the sample identifier as the **index** (first column). Must contain the following columns (used in the confounder regression):

`HbA1c`, `Age`, `Sex_0_male_1_female`, `Education`, `Smoking_0_no_1_yes`, `BMI_30_01`, `Waistcircum`, `Mean_SysBP`, `Mean_Diastolic_BP`, `Total_cholesterol`, `Triglycerides`, `MetS_IDF`

#### `OUTPUT_CSV` — Preprocessed protein matrix (auto-generated)

Path where the merged proteins + target labels are saved after Step 1. Created automatically; no input required.

---

### Option B — Bring your own protein matrix

If you already have a preprocessed protein matrix (from any platform), you can skip Step 1 entirely and start directly from Step 2.

Your CSV must have:
- One row per sample, one column per protein
- A column named **`target`** — binary label (0 = control, 1 = case)
- A column named **`multitarget`** — ordinal label (0 = control, 1 = localized, 2 = generalized); omit or duplicate `target` if not applicable
- The index column should be a sample identifier

Example:

| Corresponding_ID | ProteinA | ProteinB | ... | target | multitarget |
|-----------------|----------|----------|-----|--------|-------------|
| sample_01 | 3.12 | 1.45 | ... | 0 | 0 |
| sample_02 | 4.87 | 2.31 | ... | 1 | 2 |

Then in `main.py`, replace Step 1 with:

```python
import pandas as pd
import nestedCV as nCV
import preprocessing_postprocessing as pp

d_all_target = pd.read_csv('your_protein_matrix.csv', index_col='Corresponding_ID')
```

and proceed directly to Step 2.

---

## Output

All outputs are saved to `Results/<task>/`:

**Step 2 — Nested CV** (per task):

| File | Contents |
|------|----------|
| `<task>_nestedCV_results.xlsx` | Per-model performance: AUC, sensitivity, specificity, balanced accuracy, Brier score, ECE/MCE; one sheet per model (LR, RF, XGB) |
| `<task>_shap_analysis.xlsx` | Mean absolute SHAP value, % positive/negative, variance explained per consensus protein |
| `<task>_LR_shap_.png` | SHAP summary plot — Logistic Regression |
| `<task>_RF_shap_.png` | SHAP summary plot — Random Forest |
| `<task>_XGB_shap_.png` | SHAP summary plot — XGBoost |

Metrics are reported as **mean ± std [95% bootstrap CI]** across all outer folds and repeats.

**Step 3 — Postprocessing** (per task):

| File | Contents |
|------|----------|
| `<task>_stable_proteins_stats.xlsx` | Non-parametric test results (Mann-Whitney U) for each stable protein identified in Step 2 |
| `<task>_stable_proteins_boxplots.png` | Boxplots per stable protein, grouped by binary class labels |
| `PerioNoperio_trend_boxplots.png` | Boxplots across all three groups (control / localized / generalized) for ordinal trend analysis — PerioNoperio task only |

---

## Key methodological choices

- **Feature selection**: Boruta (all-relevant, based on Random Forest)
- **Stability threshold**: derived from Meinshausen & Bühlmann (2010) — controls the expected number of false positives
- **Hyperparameter selection**: majority vote across outer folds; tie broken by mean outer balanced accuracy
- **Calibration**: pooled Brier score, log-loss, ECE and MCE across all outer folds
- **SHAP**: computed on a single stratified k-fold pass using the consensus features and final hyperparameters
- **Class imbalance**: handled via `class_weight='balanced'` (LR, RF) and `scale_pos_weight` (XGBoost)
- **All proteins retained**: no missing-frequency filtering applied; for proteins measured in both panels, the version with lower missing frequency is used

---

## Citation

If you use this code, please cite:

> Kosho, M. X. F., Stamatelou, E., & Loos, B. G. (2026). Machine learning-based analysis of oral rinse samples to identify proteomic signatures for severe periodontitis. A pilot study. *Scientific Reports* (Manuscript in second revision).

---

## Requirements

See [requirements.txt](requirements.txt). Key dependencies:

| Package | Purpose |
|---------|---------|
| scikit-learn | CV framework, metrics, scaling |
| xgboost | XGBoost classifier |
| boruta | Boruta feature selection |
| shap | SHAP explainability |
| statsmodels | Confounder regression |
| scipy | Non-parametric tests |
