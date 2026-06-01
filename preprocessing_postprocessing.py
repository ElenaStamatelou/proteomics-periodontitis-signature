"""
preprocessing_postprocessing.py
================================
Pipeline functions for the proteomics periodontitis study.

Sections
--------
A. Preprocessing   – read raw Olink panels, merge, select proteins, attach targets
B. Task config     – shape data for each binary prediction task
C. Postprocessing  – non-parametric statistical tests
D. Confounder analysis – linear regression with backward elimination
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from scipy import stats
from scipy.stats import (kruskal, mannwhitneyu, shapiro, spearmanr,
                         ttest_ind, f_oneway, pearsonr)
from statsmodels.stats.multitest import multipletests


# ══════════════════════════════════════════════════════════════════════════════
# A. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def read_immunooncology_data(file_path):
    """Read and reshape the immuno-oncology Olink panel Excel file."""
    df = pd.read_excel(file_path)

    wide_format_data = df[['CorrespondingID', 'Assay', 'NPX']].pivot(
        index=['CorrespondingID'], columns='Assay', values='NPX'
    )
    wide_format_data.columns = wide_format_data.columns.get_level_values(0)
    d_onc = wide_format_data.reset_index()
    d_onc.set_index('CorrespondingID')

    missing_frequency_onc = df.iloc[0:92][['Assay', 'MissingFreq', 'PlateLOD']]
    missing_frequency_onc = missing_frequency_onc.rename(columns={
        'Assay': 'Protein',
        'MissingFreq': 'MissingFreqOnc',
        'PlateLOD': 'LOD_Onc'
    })
    missing_frequency_onc = missing_frequency_onc.set_index('Protein')
    missing_frequency_onc.sort_index(inplace=True)

    qc_warning_onc = df[['CorrespondingID', 'QC_Warning',
                          'QC Deviation Inc Ctrl', 'QC Deviation Det Ctrl']].drop_duplicates()
    qc_warning_onc = qc_warning_onc.rename(columns={
        'QC_Warning': 'QC_Warning_Onc',
        'QC Deviation Det Ctrl': 'QC_deviation_Det_Ctrl_Onc',
        'QC Deviation Inc Ctrl': 'QC_Deviation_Inc_Ctrl_Onc'
    })
    qc_warning_onc = qc_warning_onc.reset_index(drop=True)
    qc_warning_onc = qc_warning_onc.set_index('CorrespondingID')
    d_onc.set_index('CorrespondingID', inplace=True)

    return d_onc, missing_frequency_onc, qc_warning_onc


def read_inflammatory_data(file_path):
    """Read and reshape the inflammatory Olink panel Excel file."""
    d_inf = pd.read_excel(file_path, skiprows=3, header=0)
    d_inf = d_inf.drop(['Unnamed: 1', 'Unnamed: 2', 'Unnamed: 3'], axis=1)
    d_inf = d_inf[3:]
    d_inf = d_inf.rename(columns={'Assay': 'CorrespondingID'})

    missing_frequency_infl = d_inf.tail(4)
    missing_frequency_infl = missing_frequency_infl.set_index('CorrespondingID')
    missing_frequency_infl = missing_frequency_infl[1:3].T
    missing_frequency_infl = missing_frequency_infl.iloc[:-4]
    missing_frequency_infl = missing_frequency_infl.rename(columns={
        'Missing Data freq.': 'MissingFreqInfl',
        'LOD': 'LOD_Inf'
    })
    missing_frequency_infl.sort_index(inplace=True)

    d_inf = d_inf.iloc[:-4]

    qc_warning_inf = d_inf[['CorrespondingID', 'QC Warning',
                             'QC Deviation from median',
                             'QC Deviation from median.1']]
    qc_warning_inf = qc_warning_inf.rename(columns={
        'QC Warning': 'QC_Warning_Inf',
        'QC Deviation from median': 'QC Deviation from median_Infl',
        'QC Deviation from median.1': 'QC Deviation from median.1_Infl'
    })

    d_inf = d_inf.drop(['Plate ID', 'QC Warning', 'QC Deviation from median',
                        'QC Deviation from median.1'], axis=1)
    d_inf.set_index('CorrespondingID', inplace=True)
    d_inf = d_inf.apply(pd.to_numeric, errors='coerce')

    return d_inf, missing_frequency_infl, qc_warning_inf

def identify_protein_sets(d_inf, d_onc, missing_frequency_infl, missing_frequency_onc,
                   qc_warning_inf, qc_warning_onc):
    """
    Merge the two Olink panels and identify common vs. unique proteins.

    Returns
    -------
    d_common_proteins  : proteins present in both panels (with _x / _y suffixes)
    d_inf_unique       : proteins unique to the inflammatory panel
    d_onc_unique       : proteins unique to the immuno-oncology panel
    dp_missfreq_common : missing frequencies for common proteins
    dp_missfreq_inf    : missing frequencies for inf-unique proteins
    dp_missfreq_onc    : missing frequencies for onc-unique proteins
    dp_qc_warning      : combined QC warnings per sample
    """
    dp = pd.merge(d_inf, d_onc, on='CorrespondingID', how='outer', suffixes=('_x', '_y'))

    common_cols_x = [col for col in dp.columns if col.endswith('_x')]
    common_cols_y = [col for col in dp.columns if col.endswith('_y')]
    d_common_proteins = dp[common_cols_x + common_cols_y]

    unique_d_inf_cols = [col for col in d_inf.columns if col not in d_onc.columns]
    d_inf_unique = dp[unique_d_inf_cols]

    unique_d_onc_cols = [col for col in d_onc.columns if col not in d_inf.columns]
    d_onc_unique = dp[unique_d_onc_cols]

    d_common_proteins = d_common_proteins[sorted(d_common_proteins.columns)]
    d_inf_unique = d_inf_unique[sorted(d_inf_unique.columns)]
    d_onc_unique = d_onc_unique[sorted(d_onc_unique.columns)]

    dp_missfreq_common = pd.merge(
        missing_frequency_infl, missing_frequency_onc,
        left_on=missing_frequency_infl.index,
        right_on=missing_frequency_onc.index,
        how='inner'
    )
    dp_missfreq_common.rename(columns={'key_0': 'Protein'}, inplace=True)
    dp_missfreq_common = dp_missfreq_common.set_index('Protein')
    dp_missfreq_common.sort_index()

    dp_missfreq_inf = missing_frequency_infl.loc[
        ~missing_frequency_infl.index.isin(dp_missfreq_common.index)
    ]
    dp_missfreq_onc = missing_frequency_onc.loc[
        ~missing_frequency_onc.index.isin(dp_missfreq_common.index)
    ]

    dp_qc_warning = pd.merge(
        qc_warning_inf, qc_warning_onc,
        left_on=qc_warning_inf['CorrespondingID'],
        right_on=qc_warning_onc.index,
        how='inner'
    )
    dp_qc_warning['QC_warning_combined'] = 0
    dp_qc_warning['QC_warning_combined'] = np.where(
        (dp_qc_warning['QC_Warning_Inf'] == 'Warning') & (dp_qc_warning['QC_Warning_Onc'] == 'Warning'),
        'Warning', dp_qc_warning['QC_warning_combined']
    )
    dp_qc_warning['QC_warning_combined'] = np.where(
        (dp_qc_warning['QC_Warning_Inf'] == 'Pass') & (dp_qc_warning['QC_Warning_Onc'] == 'Pass'),
        'Pass', dp_qc_warning['QC_warning_combined']
    )
    dp_qc_warning['QC_warning_combined'] = np.where(
        (dp_qc_warning['QC_Warning_Inf'] == 'Pass') & (dp_qc_warning['QC_Warning_Onc'] == 'Warning'),
        'Pass_Infl', dp_qc_warning['QC_warning_combined']
    )
    dp_qc_warning['QC_warning_combined'] = np.where(
        (dp_qc_warning['QC_Warning_Inf'] == 'Warning') & (dp_qc_warning['QC_Warning_Onc'] == 'Pass'),
        'Pass_Onc', dp_qc_warning['QC_warning_combined']
    )
    dp_qc_warning = dp_qc_warning.set_index('CorrespondingID')
    dp_qc_warning.drop(['key_0'], axis=1, inplace=True)

    return (d_common_proteins, d_inf_unique, d_onc_unique,
            dp_missfreq_common, dp_missfreq_inf, dp_missfreq_onc, dp_qc_warning)


def process_proteins(d_common_proteins, d_missfreq_common):
    """
    For each protein common to both panels, keep the version with the lower
    missing frequency (inflammatory or immuno-oncology). All proteins are
    always retained.
    """
    d_missfreq_common = d_missfreq_common.copy()
    d_missfreq_common['protein_selection'] = np.where(
        d_missfreq_common['MissingFreqInfl'] <= d_missfreq_common['MissingFreqOnc'],
        'inf', 'onc'
    )

    for protein_name, row in d_missfreq_common.iterrows():
        col_x = f"{protein_name}_x"
        col_y = f"{protein_name}_y"

        if row['protein_selection'] == 'inf':
            if col_x in d_common_proteins.columns:
                d_common_proteins.rename(columns={col_x: protein_name}, inplace=True)
            if col_y in d_common_proteins.columns:
                d_common_proteins.drop(columns=[col_y], inplace=True)
        else:
            if col_y in d_common_proteins.columns:
                d_common_proteins.rename(columns={col_y: protein_name}, inplace=True)
            if col_x in d_common_proteins.columns:
                d_common_proteins.drop(columns=[col_x], inplace=True)

    return d_common_proteins, d_missfreq_common



def merge_unique_common(d_inf_unique, d_onc_unique, d_common_proteins):
    """Concatenate unique-inflammatory, common, and unique-oncology protein sets."""
    d_all_clean = pd.merge(d_inf_unique, d_common_proteins,
                           left_index=True, right_index=True, how='inner')
    d_all_clean = pd.merge(d_all_clean, d_onc_unique,
                           left_index=True, right_index=True, how='inner')
    return d_all_clean


def merge_with_target(d_all_clean, d_perio_target, output_path=None):
    """
    Attach clinical target variables to the protein matrix.

    Parameters
    ----------
    d_all_clean   : protein DataFrame (index = CorrespondingID)
    d_perio_target: clinical data with columns OlinkCODE, Control_0_perio_1,
                    Control_0_locperio_1_genperio_2
    output_path   : optional CSV path; if provided the result is saved there

    Returns
    -------
    d_all_target : DataFrame indexed by Corresponding_ID with 'target' and
                   'multitarget' columns appended
    """
    d_all_target = pd.merge(
        d_all_clean,
        d_perio_target[['Control_0_perio_1', 'Control_0_locperio_1_genperio_2']],
        left_on=d_all_clean.index,
        right_on=d_perio_target['OlinkCODE'],
        how='inner'
    )
    d_all_target.rename(columns={
        'Control_0_perio_1': 'target',
        'Control_0_locperio_1_genperio_2': 'multitarget',
        'key_0': 'Corresponding_ID'
    }, inplace=True)
    d_all_target.set_index('Corresponding_ID', inplace=True)

    if output_path:
        d_all_target.to_csv(output_path)
        print(f"Preprocessed data saved to {output_path}")

    return d_all_target


# ══════════════════════════════════════════════════════════════════════════════
# B. TASK CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

def input_data_config(df, prediction):
    """
    Filter and relabel the dataset for a specific binary prediction task.

    Parameters
    ----------
    df         : full protein DataFrame with 'target' and 'multitarget' columns
    prediction : one of 'PerioNoperio', 'ControlGeneral', 'ControlLocal',
                 'LocalGeneral'

    Returns
    -------
    df                : filtered/relabelled DataFrame with a single 'target' column
    outer_repeats     : number of outer CV repeats
    outer_folds       : number of outer CV folds
    inner_folds       : number of inner CV folds
    """
    if prediction == 'PerioNoperio':
        df = df.drop(columns=['multitarget'])
        outer_repeats, outer_folds, inner_folds = 20, 5, 4

    elif prediction == 'ControlGeneral':
        df = df.drop(columns=['target'])
        df = df[df['multitarget'] != 1.0]          # exclude localized
        df.rename(columns={'multitarget': 'target'}, inplace=True)
        df['target'] = df['target'].astype(int)
        df['target'] = df['target'].replace({0: 0, 2: 1})
        outer_repeats, outer_folds, inner_folds = 20, 4, 3

    elif prediction == 'ControlLocal':
        df = df.drop(columns=['target'])
        df = df[df['multitarget'] != 2.0]          # exclude generalized
        df.rename(columns={'multitarget': 'target'}, inplace=True)
        df['target'] = df['target'].astype(int)
        outer_repeats, outer_folds, inner_folds = 20, 4, 3

    elif prediction == 'LocalGeneral':
        df = df.drop(columns=['target'])
        df = df[df['multitarget'] != 0.0]          # exclude control
        df.rename(columns={'multitarget': 'target'}, inplace=True)
        df['target'] = df['target'].astype(int)
        df['target'] = df['target'].replace({1: 0, 2: 1})
        outer_repeats, outer_folds, inner_folds = 20, 4, 3

    else:
        raise ValueError(f"Unknown prediction task: {prediction!r}")

    return df, outer_repeats, outer_folds, inner_folds


# ══════════════════════════════════════════════════════════════════════════════
# C. POSTPROCESSING — NON-PARAMETRIC STATISTICAL TESTS
# ══════════════════════════════════════════════════════════════════════════════

def interpret_rank_biserial(r):
    """Interpret rank-biserial correlation effect size (Cohen's conventions)."""
    if r < 0.1:
        return "negligible"
    elif r < 0.3:
        return "small"
    elif r < 0.5:
        return "medium"
    return "large"


def mann_whitney_analysis(data, target_col='target', alpha=0.05,
                          multiple_testing_correction='fdr_bh',
                          alternative='two-sided'):
    """
    Mann-Whitney U test for two-group protein comparisons.

    Returns a DataFrame sorted by p-value with effect sizes and FDR correction.
    """
    unique_targets = sorted(data[target_col].unique())
    if len(unique_targets) != 2:
        raise ValueError(
            f"Mann-Whitney requires exactly 2 groups, found {len(unique_targets)}"
        )

    proteins = [col for col in data.columns if col != target_col]
    results = []
    for protein in proteins:
        group1 = data[data[target_col] == unique_targets[0]][protein].dropna()
        group2 = data[data[target_col] == unique_targets[1]][protein].dropna()

        if len(group1) > 0 and len(group2) > 0:
            u_stat, p_value = mannwhitneyu(group1, group2, alternative=alternative)
            n1, n2 = len(group1), len(group2)
            r = 1 - (2 * u_stat) / (n1 * n2)

            results.append({
                'protein': protein,
                'u_statistic': u_stat,
                'p_value': p_value,
                'rank_biserial_r': r,
                'median_group1': np.median(group1),
                'median_group2': np.median(group2),
                'median_difference': np.median(group2) - np.median(group1),
                'iqr_group1': np.percentile(group1, 75) - np.percentile(group1, 25),
                'iqr_group2': np.percentile(group2, 75) - np.percentile(group2, 25),
                'n_group1': n1,
                'n_group2': n2,
                'effect_size_interpretation': interpret_rank_biserial(abs(r)),
                'significant': p_value < alpha
            })

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        _, corrected_p, _, _ = multipletests(
            results_df['p_value'], alpha=alpha, method=multiple_testing_correction
        )
        results_df['p_corrected'] = corrected_p
        results_df['significant_corrected'] = corrected_p < alpha

    return results_df.sort_values('p_value')


def kruskal_wallis_analysis(data, target_col='target', alpha=0.05,
                            multiple_testing_correction='fdr_bh'):
    """
    Kruskal-Wallis test (non-parametric ANOVA) for all proteins.

    Suitable for 3+ group comparisons.
    """
    proteins = [col for col in data.columns if col != target_col]
    results = []

    for protein in proteins:
        groups, group_labels = [], []
        for tv in sorted(data[target_col].unique()):
            g = data[data[target_col] == tv][protein].dropna()
            if len(g) > 0:
                groups.append(g)
                group_labels.append(f"Group_{tv}")

        if len(groups) >= 2:
            h_stat, p_value = kruskal(*groups)
            results.append({
                'protein': protein,
                'h_statistic': h_stat,
                'p_value': p_value,
                'n_groups': len(groups),
                'group_medians': [np.median(g) for g in groups],
                'group_labels': group_labels,
                'significant': p_value < alpha
            })

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        _, corrected_p, _, _ = multipletests(
            results_df['p_value'], alpha=alpha, method=multiple_testing_correction
        )
        results_df['p_corrected'] = corrected_p
        results_df['significant_corrected'] = corrected_p < alpha

    return results_df.sort_values('p_value')


def jonckheere_terpstra_test(data, target_col='target'):
    """
    Jonckheere-Terpstra test for ordered alternatives (non-parametric trend test).

    Requires at least 3 groups in target_col ordered as 0 < 1 < 2.
    """
    proteins = [col for col in data.columns if col != target_col]
    results = []

    for protein in proteins:
        groups = [
            data[data[target_col] == tv][protein].dropna().values
            for tv in sorted(data[target_col].unique())
        ]

        if len(groups) >= 3:
            j_stat, n_comparisons = 0, 0
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    u_stat, _ = mannwhitneyu(groups[i], groups[j], alternative='two-sided')
                    j_stat += len(groups[i]) * len(groups[j]) - u_stat
                    n_comparisons += len(groups[i]) * len(groups[j])

            expected_j = n_comparisons / 2
            n_total = sum(len(g) for g in groups)
            variance_j = (n_total * (n_total - 1) * (2 * n_total + 5)) / 72

            if variance_j > 0:
                z_stat = (j_stat - expected_j) / np.sqrt(variance_j)
                p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
            else:
                z_stat, p_value = 0, 1.0

            results.append({
                'protein': protein,
                'j_statistic': j_stat,
                'expected_j': expected_j,
                'z_statistic': z_stat,
                'p_value': p_value,
                'trend_direction': 'increasing' if z_stat > 0 else 'decreasing',
                'group_medians': [np.median(g) if len(g) > 0 else np.nan for g in groups]
            })

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        _, corrected_p, _, _ = multipletests(
            results_df['p_value'], alpha=0.05, method='fdr_bh'
        )
        results_df['p_corrected'] = corrected_p
        results_df['significant_corrected'] = corrected_p < 0.05

    return results_df.sort_values('p_value')


def spearman_trend_test(data, target_col='target'):
    """Spearman correlation as a monotonic trend test for ordinal target."""
    proteins = [col for col in data.columns if col != target_col]
    results = []

    for protein in proteins:
        clean_data = data[[protein, target_col]].dropna()
        if len(clean_data) > 3:
            rho, p_value = stats.spearmanr(clean_data[protein], clean_data[target_col])
            results.append({
                'protein': protein,
                'spearman_rho': rho,
                'p_value': p_value,
                'trend_direction': 'positive' if rho > 0 else 'negative',
                'n_samples': len(clean_data)
            })

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        _, corrected_p, _, _ = multipletests(
            results_df['p_value'], alpha=0.05, method='fdr_bh'
        )
        results_df['p_corrected'] = corrected_p
        results_df['significant_corrected'] = corrected_p < 0.05

    return results_df.reindex(
        results_df['spearman_rho'].abs().sort_values(ascending=False).index
    )


def nonparametric_analysis(data, target_col='target', create_plots=True,
                           top_n=10, group_names_map=None, save_path=None):
    """
    Comprehensive non-parametric analysis: selects the appropriate test(s)
    based on the number of groups and returns all results.

    For 2 groups  -> Mann-Whitney U
    For 3+ groups -> Kruskal-Wallis + Jonckheere-Terpstra + Spearman trend

    Parameters
    ----------
    data           : DataFrame with protein columns and target column
    target_col     : name of the binary/ordinal target column
    create_plots   : whether to create box plots
    top_n          : max number of proteins to plot (ranked by p-value)
    group_names_map: dict mapping target values to display labels
    save_path      : if provided, save the figure to this file path instead
                     of displaying it (e.g. 'Results/PerioNoperio/boxplots.png')
    """
    unique_targets = sorted(data[target_col].unique())
    n_groups = len(unique_targets)
    results = {}

    if n_groups == 2:
        mw_results = mann_whitney_analysis(data, target_col)
        results['mann_whitney'] = mw_results
        main_results = mw_results

    elif n_groups >= 3:
        kw_results = kruskal_wallis_analysis(data, target_col)
        results['kruskal_wallis'] = kw_results
        jt_results = jonckheere_terpstra_test(data, target_col)
        results['jonckheere_terpstra'] = jt_results
        spearman_results = spearman_trend_test(data, target_col)
        results['spearman_trend'] = spearman_results
        main_results = kw_results

    else:
        print("Need at least 2 groups.")
        return results

    if create_plots:
        proteins_to_plot = main_results.head(top_n)['protein'].tolist()
        n_plots = len(proteins_to_plot)

        if n_plots > 0:
            ncols = min(n_plots, 5)
            nrows = (n_plots + ncols - 1) // ncols  # ceiling division
            fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
            axes = np.array(axes).flatten()

            def _fmt_p(p):
                if p < 0.001: return 'p≤0.001'
                if p < 0.01:  return 'p≤0.01'
                if p < 0.05:  return 'p≤0.05'
                return 'ns'

            for i, protein in enumerate(proteins_to_plot):
                data_melted = []
                for tv in unique_targets:
                    subset = data[data[target_col] == tv][protein].dropna()
                    gname = group_names_map.get(tv, str(tv)) if group_names_map else str(tv)
                    data_melted.extend({'protein_level': v, 'group': gname} for v in subset)

                plot_data = pd.DataFrame(data_melted)
                if len(plot_data) > 0:
                    sns.boxplot(data=plot_data, x='group', y='protein_level', ax=axes[i])
                    row = main_results[main_results['protein'] == protein].iloc[0]
                    axes[i].set_title(
                        f'{protein}\n{_fmt_p(row["p_value"])}  |  p_adj {_fmt_p(row["p_corrected"])}'
                    )
                    axes[i].set_ylabel('NPX')
                    axes[i].set_xlabel('')

            for i in range(n_plots, len(axes)):
                fig.delaxes(axes[i])

            plt.tight_layout()
            plt.subplots_adjust(wspace=0.3)

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"Box plots saved to {save_path}")
            else:
                plt.show()

    if n_groups == 2:
        sig = mw_results['significant_corrected'].sum()
        print(f"\nSignificant after FDR correction: {sig}/{len(mw_results)}")

    else:
        # For each protein tested, report whether it shows a significant trend
        proteins_tested = kw_results['protein'].tolist()
        print(f"\nTrend significance per protein (FDR-corrected):")
        print(f"  {'Protein':<25} {'Kruskal-Wallis':<18} {'Jonckheere-Terpstra':<22} {'Spearman'}")
        print(f"  {'-'*25} {'-'*18} {'-'*22} {'-'*10}")
        for protein in proteins_tested:
            kw_row = kw_results[kw_results['protein'] == protein]
            jt_row = jt_results[jt_results['protein'] == protein] if len(jt_results) > 0 else pd.DataFrame()
            sp_row = spearman_results[spearman_results['protein'] == protein] if len(spearman_results) > 0 else pd.DataFrame()

            kw_sig = 'yes' if not kw_row.empty and kw_row.iloc[0]['significant_corrected'] else 'no'
            jt_sig = 'yes' if not jt_row.empty and jt_row.iloc[0]['significant_corrected'] else 'no'
            sp_sig = 'yes' if not sp_row.empty and sp_row.iloc[0]['significant_corrected'] else 'no'
            print(f"  {protein:<25} {kw_sig:<18} {jt_sig:<22} {sp_sig}")

    return results


# ── Normality-aware per-protein tests ────────────────────────────────────────

def _fmt_sig(p):
    """Format a p-value as a significance threshold label."""
    if p < 0.001: return 'p≤0.001'
    if p < 0.01:  return 'p≤0.01'
    if p < 0.05:  return 'p≤0.05'
    return 'ns'


def _protein_normality(data, protein, target_col):
    """Return True if the protein passes Shapiro-Wilk (p > 0.05) in ALL groups."""
    for tv in data[target_col].unique():
        vals = data[data[target_col] == tv][protein].dropna()
        if len(vals) < 3:
            return False
        _, p = shapiro(vals)
        if p <= 0.05:
            return False
    return True


def two_group_test(data, protein, target_col):
    """t-test if both groups are normal, Mann-Whitney otherwise.

    Returns (test_name, p_value).
    """
    unique_targets = sorted(data[target_col].unique())
    g1 = data[data[target_col] == unique_targets[0]][protein].dropna()
    g2 = data[data[target_col] == unique_targets[1]][protein].dropna()
    if _protein_normality(data, protein, target_col):
        _, p = ttest_ind(g1, g2)
        return 't-test', float(p)
    else:
        _, p = mannwhitneyu(g1, g2, alternative='two-sided')
        return 'Mann-Whitney', float(p)


def multi_group_test(data, protein, target_col):
    """One-way ANOVA if all groups are normal, Kruskal-Wallis otherwise.

    Returns (test_name, p_value).
    """
    groups = [
        data[data[target_col] == tv][protein].dropna()
        for tv in sorted(data[target_col].unique())
    ]
    if _protein_normality(data, protein, target_col):
        _, p = f_oneway(*groups)
        return 'ANOVA', float(p)
    else:
        _, p = kruskal(*groups)
        return 'Kruskal-Wallis', float(p)


def trend_test(data, protein, target_col):
    """Linear regression if normal, Jonckheere-Terpstra otherwise.

    Returns (test_name, p_value, direction).
    """
    clean = data[[protein, target_col]].dropna()
    if _protein_normality(data, protein, target_col):
        X = sm.add_constant(clean[target_col].astype(float))
        model = sm.OLS(clean[protein].astype(float), X).fit()
        p = float(model.pvalues[target_col])
        direction = 'increasing' if model.params[target_col] > 0 else 'decreasing'
        return 'Linear', p, direction
    else:
        groups = [
            data[data[target_col] == tv][protein].dropna().values
            for tv in sorted(data[target_col].unique())
        ]
        j_stat, n_comp = 0, 0
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                u, _ = mannwhitneyu(groups[i], groups[j], alternative='two-sided')
                j_stat += len(groups[i]) * len(groups[j]) - u
                n_comp  += len(groups[i]) * len(groups[j])
        expected = n_comp / 2
        n_total  = sum(len(g) for g in groups)
        var = (n_total * (n_total - 1) * (2 * n_total + 5)) / 72
        if var > 0:
            z = (j_stat - expected) / np.sqrt(var)
            p = float(2 * (1 - stats.norm.cdf(abs(z))))
        else:
            z, p = 0.0, 1.0
        direction = 'increasing' if z > 0 else 'decreasing'
        return 'JT', p, direction


def correlation_test(data, protein, target_col):
    """Pearson if normal, Spearman otherwise.

    Returns (test_name, coefficient, p_value).
    """
    clean = data[[protein, target_col]].dropna()
    if _protein_normality(data, protein, target_col):
        r, p = pearsonr(clean[protein], clean[target_col])
        return 'Pearson', float(r), float(p)
    else:
        rho, p = spearmanr(clean[protein], clean[target_col])
        return 'Spearman', float(rho), float(p)


def _make_boxplots(data, results_df, proteins, target_col,
                   group_names_map, unique_targets, save_path):
    """Create box plots for a list of proteins with significance in titles."""
    n_plots = len(proteins)
    if n_plots == 0:
        return
    ncols = min(n_plots, 5)
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    for i, protein in enumerate(proteins):
        data_melted = []
        for tv in unique_targets:
            subset = data[data[target_col] == tv][protein].dropna()
            gname = group_names_map.get(tv, str(tv)) if group_names_map else str(tv)
            data_melted.extend({'protein_level': v, 'group': gname} for v in subset)
        plot_data = pd.DataFrame(data_melted)
        if len(plot_data) > 0:
            sns.boxplot(data=plot_data, x='group', y='protein_level', ax=axes[i])
            row = results_df[results_df['protein'] == protein].iloc[0]
            axes[i].set_title(
                f'{protein}\n{_fmt_sig(row["p_value"])}  |  p_adj {_fmt_sig(row["p_corrected"])}'
            )
            axes[i].set_ylabel('NPX')
            axes[i].set_xlabel('')

    for i in range(n_plots, len(axes)):
        fig.delaxes(axes[i])
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Box plots saved to {save_path}")
    else:
        plt.show()


def stable_protein_statistics(data, stable_proteins, target_col='target',
                               group_names_map=None, save_path=None):
    """
    Normality-aware statistical tests for stable proteins identified by nestedCV.

    For 2 groups: t-test (normal) or Mann-Whitney (non-normal) per protein.
    For 3 groups: ANOVA/KW + Linear/JT + Pearson/Spearman per protein.

    FDR correction (BH) applied across proteins within each test type.
    Prints a clean table; creates and saves box plots.

    Returns a DataFrame (2 groups) or dict of DataFrames (3 groups).
    """
    unique_targets = sorted(data[target_col].unique())
    n_groups = len(unique_targets)

    if n_groups == 2:
        rows = []
        for protein in stable_proteins:
            tname, p = two_group_test(data, protein, target_col)
            rows.append({'protein': protein, 'test': tname, 'p_value': p})

        results_df = pd.DataFrame(rows)
        if len(results_df) > 0:
            _, p_adj, _, _ = multipletests(results_df['p_value'], method='fdr_bh')
            results_df['p_corrected'] = p_adj

        print(f"  {'Protein':<25} {'Test':<14} {'p':<10} {'p_adj'}")
        print(f"  {'-'*25} {'-'*14} {'-'*10} {'-'*10}")
        for _, row in results_df.iterrows():
            print(f"  {row['protein']:<25} {row['test']:<14} "
                  f"{_fmt_sig(row['p_value']):<10} {_fmt_sig(row['p_corrected'])}")

        _make_boxplots(data, results_df, stable_proteins, target_col,
                       group_names_map, unique_targets, save_path)
        return results_df

    elif n_groups >= 3:
        group_rows, trend_rows, corr_rows = [], [], []
        for protein in stable_proteins:
            gname, gp          = multi_group_test(data, protein, target_col)
            tname, tp, tdir    = trend_test(data, protein, target_col)
            cname, ccoef, cp   = correlation_test(data, protein, target_col)
            group_rows.append({'protein': protein, 'test': gname, 'p_value': gp})
            trend_rows.append({'protein': protein, 'test': tname, 'p_value': tp,
                                'direction': tdir})
            corr_rows.append({'protein':  protein, 'test': cname, 'coef': ccoef,
                               'p_value': cp})

        group_df = pd.DataFrame(group_rows)
        trend_df = pd.DataFrame(trend_rows)
        corr_df  = pd.DataFrame(corr_rows)

        for df in [group_df, trend_df, corr_df]:
            if len(df) > 0:
                _, p_adj, _, _ = multipletests(df['p_value'], method='fdr_bh')
                df['p_corrected'] = p_adj

        # Print table
        print(f"  {'Protein':<25} {'Group differences':<26} "
              f"{'Trend':<26} {'Correlation'}")
        print(f"  {'':<25} {'(ANOVA / Kruskal-Wallis)':<26} "
              f"{'(Linear / JT)':<26} {'(Pearson / Spearman)'}")
        print(f"  {'-'*25} {'-'*26} {'-'*26} {'-'*22}")
        for protein in stable_proteins:
            gr = group_df[group_df['protein'] == protein].iloc[0]
            tr = trend_df[trend_df['protein'] == protein].iloc[0]
            cr = corr_df[corr_df['protein']  == protein].iloc[0]
            g_cell = f"{gr['test']:<16} {_fmt_sig(gr['p_corrected'])}"
            t_cell = f"{tr['test']:<8} {_fmt_sig(tr['p_corrected'])} ({tr['direction'][:1].upper()})"
            c_cell = f"{cr['test']:<10} {_fmt_sig(cr['p_corrected'])}"
            print(f"  {protein:<25} {g_cell:<26} {t_cell:<26} {c_cell}")

        return {'group_differences': group_df, 'trend': trend_df, 'correlation': corr_df}

    else:
        print("  Need at least 2 groups.")
        return {}


# ══════════════════════════════════════════════════════════════════════════════
# D. CONFOUNDER ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def _residual_normality_p(model):
    """Return Shapiro-Wilk p-value on model residuals, or None if insufficient data."""
    residuals = model.resid
    if len(residuals) >= 3:
        _, p = shapiro(residuals)
        return float(p)
    return None


def _fmt_p_exact(p):
    """Format a p-value as a short string (exact to 3 dp, or <0.001)."""
    if p is None:
        return 'n/a'
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def confounder_analysis(df, protein, disease_label, confounders, use_robust_se=False):
    """
    Confounder analysis following SPSS methodology.

    Automatically selects between:
      - Multivariable regression with backward elimination (n >= 10 * n_predictors)
      - Univariate selection then multivariable regression

    Prints a concise summary: selected confounders, residual normality,
    and p-values of target + selected variables in the final model.
    """
    df = df.copy()
    for col in [protein, disease_label] + confounders:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=[protein, disease_label])

    n_samples = len(df)
    n_predictors = len(confounders) + 1
    satisfied = n_predictors <= n_samples / 10

    def _fit(X_df, y_series):
        X = sm.add_constant(X_df)
        return (sm.OLS(y_series, X).fit(cov_type='HC3')
                if use_robust_se else sm.OLS(y_series, X).fit())

    if satisfied:
        # ── Approach 1: backward elimination ────────────────────────────────
        df_full = df[[protein, disease_label] + confounders].dropna()
        current_predictors = [disease_label] + confounders

        while True:
            model = _fit(df_full[current_predictors], df_full[protein])
            pvalues = model.pvalues.drop('const', errors='ignore')
            max_pvalue = pvalues.max()
            if max_pvalue > 0.1 and len(current_predictors) > 1:
                current_predictors.remove(pvalues.idxmax())
            else:
                break

        final_model = _fit(df_full[current_predictors], df_full[protein])
        selected_confounders = [v for v in current_predictors if v != disease_label]
        approach = 'backward elimination'

    else:
        # ── Approach 2: univariate selection then multivariable ──────────────
        univariate_results = []
        for conf in confounders:
            df_sub = df[[protein, disease_label, conf]].dropna()
            if len(df_sub) == 0:
                continue
            model = _fit(df_sub[[disease_label, conf]], df_sub[protein])
            univariate_results.append({
                'Confounder': conf,
                'Confounder_pvalue': model.pvalues[conf],
            })

        if not univariate_results:
            print(f"  {protein}: no valid confounder data — skipping.")
            return

        univariate_df = pd.DataFrame(univariate_results)
        selected_confounders = (
            univariate_df[univariate_df['Confounder_pvalue'] <= 0.1]['Confounder'].tolist()
        )

        independent_vars = [disease_label] + selected_confounders
        df_multi = df[[protein, disease_label] + selected_confounders].dropna()
        if df_multi.empty or len(independent_vars) == 0:
            print(f"  {protein}: no variables selected — skipping.")
            return

        final_model = _fit(df_multi[independent_vars], df_multi[protein])
        approach = 'univariate selection'

    # ── Print concise summary ────────────────────────────────────────────────
    residual_p = _residual_normality_p(final_model)
    pvals = final_model.pvalues.drop('const', errors='ignore')
    coefs = final_model.params.drop('const', errors='ignore')

    # Univariate selected confounders (only for approach 2)
    if approach == 'univariate selection' and selected_confounders:
        conf_str = ', '.join(
            f"{c} (p={_fmt_p_exact(univariate_df.loc[univariate_df['Confounder']==c, 'Confounder_pvalue'].iloc[0])})"
            for c in selected_confounders
        )
    elif approach == 'backward elimination' and selected_confounders:
        conf_str = ', '.join(selected_confounders)
    else:
        conf_str = 'none'

    print(f"  Confounders selected (p≤0.1): {conf_str}")
    print(f"  Residuals — Shapiro-Wilk p={_fmt_p_exact(residual_p)}")
    print(f"  {'Variable':<28} {'Coefficient':>12}   p-value")
    print(f"  {'-'*28} {'-'*12}   {'-'*10}")
    for var in pvals.index:
        print(f"  {var:<28} {coefs[var]:>12.4f}   {_fmt_p_exact(pvals[var])}")


def run_confounder_analysis(df, protein_disease_matches, confounder_df,
                            confounders, use_robust_se=False):
    """
    Run confounder_analysis() for each (protein, target) pair in the list.

    Parameters
    ----------
    df                     : protein DataFrame (indexed by sample ID)
    protein_disease_matches: list of dicts, each with keys 'protein' and 'target'
                             e.g. [{"protein": "HGF", "target": "target"}, ...]
    confounder_df          : DataFrame with confounder columns, same index as df
    confounders            : list of confounder column names
    use_robust_se          : passed to confounder_analysis()
    """
    merged_df = pd.merge(df, confounder_df, left_index=True, right_index=True, how='inner')

    for match in protein_disease_matches:
        protein = match['protein']
        target = match['target']
        print(f"\n  {protein}")
        confounder_analysis(merged_df, protein, target, confounders,
                            use_robust_se=use_robust_se)
