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

import ast

GROUP_LABELS = {
    'PerioNoperio':   {0: 'No periodontitis', 1: 'Periodontitis'},
    'ControlGeneral': {0: 'Control',           2: 'Generalized periodontitis'},
    'ControlLocal':   {0: 'Control',           1: 'Localized periodontitis'},
    'LocalGeneral':   {1: 'Localized',         2: 'Generalized'},
}

def _load_stable_proteins(pred):
    """Read stable proteins (union across LR/RF/XGB) from a nestedCV results file."""
    results_path = os.path.join(_HERE, 'Results', pred, f'{pred}_nestedCV_results.xlsx')
    if not os.path.exists(results_path):
        return None
    stable = set()
    for sheet_df in pd.read_excel(results_path, sheet_name=None).values():
        raw = sheet_df['stable_features'].iloc[0]
        feats = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if isinstance(feats, list):
            stable.update(feats)
    return stable

# ── Binary comparisons: stable proteins per task ─────────────────────────────
print("\n--- Post-hoc statistical analysis: stable proteins (binary) ---")
for pred in PREDICTIONS:
    stable_proteins = _load_stable_proteins(pred)
    if stable_proteins is None:
        print(f"\n  {pred}: results file not found, skipping.")
        continue

    df_task, _, _, _ = pp.input_data_config(d_all_target.copy(), pred)
    stable_proteins = [p for p in stable_proteins if p in df_task.columns]

    if not stable_proteins:
        print(f"\n  {pred}: no stable proteins identified — skipping.")
        continue

    print(f"\n  {pred}: {stable_proteins}")
    save_path = os.path.join(_HERE, 'Results', pred, f'{pred}_stable_proteins_boxplots.png')
    stats_results = pp.stable_protein_statistics(
        df_task, stable_proteins,
        target_col='target',
        group_names_map=GROUP_LABELS.get(pred),
        save_path=save_path
    )
    stats_excel_path = os.path.join(
        _HERE, 'Results', pred, f'{pred}_stable_proteins_stats.xlsx'
    )
    if isinstance(stats_results, pd.DataFrame):
        stats_results.to_excel(stats_excel_path, index=False)
    elif isinstance(stats_results, dict):
        with pd.ExcelWriter(stats_excel_path, engine='openpyxl') as writer:
            for k, df in stats_results.items():
                df.to_excel(writer, sheet_name=k[:31], index=False)
    print(f"  Results saved to {stats_excel_path}")

# ── Ordinal trend: stable proteins from PerioNoperio (3 groups) ──────────────
print("\n--- Ordinal trend: stable proteins from PerioNoperio (control < localized < generalized) ---")
stable_perio = _load_stable_proteins('PerioNoperio')
if stable_perio:
    d3 = d_all_target.drop(columns=['target']).rename(columns={'multitarget': 'target'})
    stable_in_d3 = [p for p in stable_perio if p in d3.columns]
    if stable_in_d3:
        trend_path = os.path.join(
            _HERE, 'Results', 'PerioNoperio', 'PerioNoperio_trend_boxplots.png'
        )
        pp.stable_protein_statistics(
            d3, stable_in_d3,
            target_col='target',
            group_names_map={0: 'No periodontitis', 1: 'Localized', 2: 'Generalized'},
            save_path=trend_path
        )
    else:
        print("  No stable proteins found in 3-group dataset.")
else:
    print("  PerioNoperio results not found — skipping.")

# ── Confounder analysis ───────────────────────────────────────────────────────
print("\n--- Confounder Analysis ---")
confounder_df = pd.read_csv(FILE_CONFOUNDER, index_col=0)

for pred in PREDICTIONS:
    stable_proteins = _load_stable_proteins(pred)
    if stable_proteins is None:
        print(f"\n  {pred}: results file not found, skipping.")
        continue

    df_task, _, _, _ = pp.input_data_config(d_all_target.copy(), pred)
    stable_proteins = [p for p in stable_proteins if p in df_task.columns]

    if not stable_proteins:
        print(f"\n  {pred}: no stable proteins — skipping confounder analysis.")
        continue

    print(f"\n  {pred}: {stable_proteins}")
    matches = [{"protein": p, "target": "target"} for p in stable_proteins]
    pp.run_confounder_analysis(df_task, matches, confounder_df, CONFOUNDERS)

print("\nPipeline complete.")
