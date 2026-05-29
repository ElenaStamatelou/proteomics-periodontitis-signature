#!/usr/bin/env python3
"""
main.py
=======
Full pipeline entry point for the proteomics periodontitis study.

Steps
-----
1. PREPROCESSING  – read raw Olink panels → all_proteins.csv
2. NESTED CV      – repeated stratified nested CV for each prediction task
3. POSTPROCESSING – non-parametric tests + confounder analysis

Usage
-----
    python main.py
"""

import os
import sys
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, '..', '..')   # Proteomics/
_DATA = os.path.join(_ROOT, 'Data')

sys.path.insert(0, _HERE)
import preprocessing_postprocessing as pp
import nestedCV as nCV


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — edit these paths to match your data location
# ══════════════════════════════════════════════════════════════════════════════

FILE_INFL = os.path.join(
    _DATA, 'PACMEL_inflammatory',
    'Data_PACMEL_Olink_Proteomics_comma_wo_MUMC.xlsx'
)
FILE_ONC = os.path.join(
    _DATA, 'Immuno_oncology',
    'BL_Am_apr2024_NPX_spoelvocht with corresponding ID.xlsx'
)
FILE_TARGET = os.path.join(
    _DATA, 'PACMEL_inflammatory', 'perio_clinical_data.csv'
)
FILE_CONFOUNDER = os.path.join(
    _DATA, 'PACMEL_inflammatory',
    'SPSS_PACMEL_proteomics_wo_axium_shortened_23-6.csv'
)
OUTPUT_CSV = os.path.join(_DATA, 'all_proteins.csv')

# Prediction tasks to run in nested CV
PREDICTIONS = ['PerioNoperio', 'ControlGeneral', 'ControlLocal', 'LocalGeneral']

CONFOUNDERS = [
    "HbA1c", "Age", "Sex_0_male_1_female", "Education", "Smoking_0_no_1_yes",
    "BMI_30_01", "Waistcircum", "Mean_SysBP", "Mean_Diastolic_BP",
    "Total_cholesterol", "Triglycerides", "MetS_IDF"
]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 1: PREPROCESSING")
print("=" * 70)

# Read the two Olink panels
d_inf, missing_frequency_infl, qc_warning_inf = pp.read_inflammatory_data(FILE_INFL)
d_onc, missing_frequency_onc, qc_warning_onc = pp.read_immunooncology_data(FILE_ONC)

print(f"Inflammatory panel:    {d_inf.shape[0]} samples, {d_inf.shape[1]} proteins")
print(f"Immuno-oncology panel: {d_onc.shape[0]} samples, {d_onc.shape[1]} proteins")

# Merge panels and split into common / unique protein sets
(d_common_proteins, d_inf_unique, d_onc_unique,
 d_missfreq_common, d_missfreq_inf, d_missfreq_onc,
 d_qc_warning) = pp.identify_protein_sets(
    d_inf, d_onc,
    missing_frequency_infl, missing_frequency_onc,
    qc_warning_inf, qc_warning_onc
)
print(f"{len(d_missfreq_common)} proteins common to both panels")

# For common proteins: keep the panel version with the lower missing frequency.
d_common_proteins, d_missfreq_common = pp.process_proteins(
    d_common_proteins, d_missfreq_common
)

# Merge unique + common protein sets
d_all_clean = pp.merge_unique_common(d_inf_unique, d_onc_unique, d_common_proteins)

# Attach clinical target variables and save
d_perio_target = pd.read_csv(FILE_TARGET)
d_all_target = pp.merge_with_target(d_all_clean, d_perio_target, output_path=OUTPUT_CSV)

print(f"\nFinal dataset: {d_all_target.shape[0]} samples, "
      f"{d_all_target.shape[1] - 2} proteins + 2 target columns")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — NESTED CROSS-VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 2: NESTED CROSS-VALIDATION")
print("=" * 70)

for pred in PREDICTIONS:
    print(f"\n{'─' * 60}")
    print(f"Prediction task: {pred}")
    print(f"{'─' * 60}")

    df_task, outer_repeats, outer_folds, inner_folds = pp.input_data_config(
        d_all_target.copy(), pred
    )
    outer_repeats = 1
    print(f"  Samples: {df_task.shape[0]}  |  "
          f"Classes: {df_task['target'].value_counts().to_dict()}")
    print(f"  CV scheme: {outer_repeats}x{outer_folds} outer folds, "
          f"{inner_folds} inner folds")

    nCV.main_nestedCV(df_task, outer_folds, outer_repeats, inner_folds, pred)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — POSTPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 3: POSTPROCESSING — STATISTICAL ANALYSIS")
print("=" * 70)

# ── Non-parametric tests ─────────────────────────────────────────────────────

print("\n--- Perio vs No Perio (binary) ---")
pp.nonparametric_analysis(
    d_all_target.drop(columns=['multitarget']),
    target_col='target',
    group_names_map={0: 'no periodontitis', 1: 'periodontitis'}
)

print("\n--- Generalized Perio vs No Perio (binary) ---")
d02 = d_all_target[d_all_target['multitarget'].isin([0.0, 2.0])].copy()
pp.nonparametric_analysis(
    d02.drop(columns=['target']).rename(columns={'multitarget': 'target'}),
    target_col='target',
    group_names_map={0: 'no periodontitis', 2: 'generalized periodontitis'}
)

print("\n--- Localized Perio vs No Perio (binary) ---")
d01 = d_all_target[d_all_target['multitarget'].isin([0.0, 1.0])].copy()
pp.nonparametric_analysis(
    d01.drop(columns=['target']).rename(columns={'multitarget': 'target'}),
    target_col='target',
    group_names_map={0: 'no periodontitis', 1: 'localized periodontitis'}
)

print("\n--- All three groups (ordinal trend tests) ---")
pp.nonparametric_analysis(
    d_all_target.drop(columns=['target']).rename(columns={'multitarget': 'target'}),
    target_col='target',
    group_names_map={0: 'no periodontitis', 1: 'localized', 2: 'generalized'}
)

# ── Confounder analysis ───────────────────────────────────────────────────────
# Stable proteins are read automatically from the nestedCV results Excel files.
# For each prediction task, the union of stable features across LR / RF / XGB
# is used. The correct filtered dataset is derived via input_data_config.

import ast

print("\n--- Confounder Analysis ---")
confounder_df = pd.read_csv(FILE_CONFOUNDER, index_col=0)

for pred in PREDICTIONS:
    results_path = os.path.join(_HERE, 'Results', pred, f'{pred}_nestedCV_results.xlsx')
    if not os.path.exists(results_path):
        print(f"\n  {pred}: results file not found, skipping.")
        continue

    # Collect stable features across all models (union)
    stable_proteins = set()
    for sheet_df in pd.read_excel(results_path, sheet_name=None).values():
        raw = sheet_df['stable_features'].iloc[0]
        feats = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if isinstance(feats, list):
            stable_proteins.update(feats)

    df_task, _, _, _ = pp.input_data_config(d_all_target.copy(), pred)
    stable_proteins = [p for p in stable_proteins if p in df_task.columns]

    if not stable_proteins:
        print(f"\n  {pred}: no stable proteins found, skipping confounder analysis.")
        continue

    print(f"\n  {pred}: confounder analysis for {stable_proteins}")
    matches = [{"protein": p, "target": "target"} for p in stable_proteins]
    pp.run_confounder_analysis(df_task, matches, confounder_df, CONFOUNDERS)

print("\nPipeline complete.")
