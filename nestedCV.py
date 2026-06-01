"""
nestedCV.py
===========
Repeated stratified nested cross-validation pipeline with Boruta feature
selection, Logistic Regression, Random Forest, and XGBoost classifiers,
and SHAP-based feature importance analysis.

Entry point: main_nestedCV(df, outer_folds, outer_repeats, inner_folds, pred)
"""

import os
import warnings
warnings.filterwarnings('ignore')
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import multiprocessing as mp
import shap

from boruta import BorutaPy
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, brier_score_loss, confusion_matrix,
    log_loss, precision_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

def calculate_stability_threshold(p, q, E_V):
    """
    Calculate stability selection threshold based on Meinshausen & Bühlmann (2010).

    Parameters:
    -----------
    p : int
        Total number of features/proteins in dataset
    q : int
        Expected number of relevant features (what you hope to find)
    E_V : float
        Expected number of false positives to tolerate (typically 1-5)
    return_details : bool
        If True, returns detailed interpretation

    Returns:
    --------
    float or dict : threshold value or detailed results

    Reference:
    ----------
    Meinshausen & Bühlmann (2010). Stability Selection.
    Journal of the Royal Statistical Society Series B, 72(4), 417-473.
    """

    # Input validation
    if p <= 0 or q <= 0 or E_V < 0:
        raise ValueError("p and q must be positive, E_V must be non-negative")

    if q > p:
        raise ValueError(f"Expected features (q={q}) cannot exceed total features (p={p})")

    # Calculate threshold using M&B formula
    # Formula: E[V] ≤ (q²)/(2πthr - 1) × (1/p)
    # Rearranged: πthr ≥ 0.5 × (1 + q²/(p × E[V]))

    if E_V == 0:
        # Special case: no false positives tolerated
        threshold = 1.0
    else:
        threshold = 0.5 * (1 + (q**2) / (p * E_V))

    # Ensure threshold is in valid range [0.5, 1]
    threshold = np.clip(threshold, 0.5, 1.0)


    return round(threshold, 2)

def get_optimal_n_jobs():
    """
    Dynamically determine optimal number of parallel jobs based on available resources
    """
    total_cpus = mp.cpu_count()

    # Use 75% of available CPUs, leaving some for system processes
    # Minimum of 1, maximum of 16 to prevent oversubscription in most cases
    optimal_jobs = max(1, min(int(total_cpus * 0.75), 16))
    return optimal_jobs

def feature_selection(X, y, rs):
    """
    Perform feature selection using cross-validation to identify stable features across k folds.
    The function applies either Boruta or RFE feature selection methods based on the specified method name.
    It counts the number of times each feature is selected across the folds and identifies features that are selected in at least half of the folds.
    """
    n_jobs = get_optimal_n_jobs()
    # Boruta feature selection is based on statistical significance and not on model performance
    rf = RandomForestClassifier(n_estimators=100, random_state=rs, n_jobs=n_jobs, class_weight='balanced')
    boruta = BorutaPy(rf, n_estimators='auto', max_iter=50, random_state=rs, verbose=0)
    boruta.fit(X.values, y.values)
    mask = boruta.support_
    selected_cols = X.columns[mask]
    return list(selected_cols)

def calculate_balanced_accuracy(y_true, y_pred):
    """Calculate balanced accuracy - better for imbalanced datasets"""
    return balanced_accuracy_score(y_true, y_pred)

def calculate_specificity(y_true, y_pred):
    """
    Calculate the specificity given true and predicted labels.
    Specificity measures the proportion of healthy that are correctly identified.

    Parameters:
    y_true(array): True binary labels (0 or 1).
    y_pred(array): Predicted binary labels (0 or 1).

    Returns:
    specificity (True Negatives / (True Negatives + False Positives)).
    If the denominator is zero, returns NaN.
    """
    # Calculate confusion matrix
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    # Calculate specificity, NaN is denominator is 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return specificity

def calculate_sensitivity(y_true, y_pred):
    """
    Calculate the sensitivity given true and predicted labels.
    Sensitivity measures the proportion of unhealthy that are correctly identified.

    Parameters:
    y_true (array): True binary labels (0 or 1).
    y_pred (array): Predicted binary labels (0 or 1).

    Returns:
    Sensitivity (True Positives / (True Positives + False Negatives)).
    If the denominator is zero, returns NaN.
    """
    # Calculate confusion matrix
    _, _, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    # Calculate sensitivity, NaN is denominator is 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    return sensitivity

def compute_ece_mce(y_true, y_prob, n_bins=5):
    """
    Compute Expected Calibration Error and Maximum Calibration Error.
    Uses n_bins=5 by default for stability with small sample sizes.
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy='uniform'
    )
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])
    bin_counts = np.array([np.sum(bin_indices == i) for i in range(n_bins)])
    non_empty = bin_counts > 0
    bin_counts_non_empty = bin_counts[non_empty]
    n_samples = len(y_true)
    abs_diffs = np.abs(fraction_of_positives - mean_predicted_value)
    ece = np.sum((bin_counts_non_empty / n_samples) * abs_diffs)
    mce = np.max(abs_diffs)
    return ece, mce

def compute_optimal_threshold(y_true, y_prob):
    """
    Find the threshold that maximizes Youden's J statistic
    (sensitivity + specificity - 1).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    youdens_j = tpr - fpr
    optimal_idx = np.argmax(youdens_j)
    return thresholds[optimal_idx]

def bootstrap_confidence_interval(cv_results, confidence_level=0.95, n_bootstrap=1000):
    """
    Calculate bootstrap confidence intervals from CV results.

    Parameters:
    cv_results (list): List of metric values from CV folds
    confidence_level (float): Confidence level (default 0.95)
    n_bootstrap (int): Number of bootstrap samples

    Returns:
    [lower_bound, upper_bound]
    """
    bootstrap_means = []
    n = len(cv_results)

    for _ in range(n_bootstrap):
        # Resample with replacement
        bootstrap_sample = np.random.choice(cv_results, size=n, replace=True)
        bootstrap_means.append(np.mean(bootstrap_sample))

    # Calculate percentiles
    alpha = (1 - confidence_level) / 2
    lower = np.percentile(bootstrap_means, alpha * 100)
    upper = np.percentile(bootstrap_means, (1 - alpha) * 100)

    return [round(float(lower), 2), round(float(upper), 2)]

def analyze_feature_consensus(all_feature_sets, all_feature_names, consensus_threshold):
    """
    Enhanced consensus analysis with multiple selection strategies.

    Parameters:
    all_feature_sets: List of lists, each containing selected features from one CV run
    consensus_threshold: Minimum frequency for consensus selection (0.8 = 80%)
    alpha: Significance level for binomial test

    Returns:
    dict with consensus features, stability metrics, and selection details
    """
    # Flatten all selections and count total runs
    all_selections = [feat for feature_set in all_feature_sets for feat in feature_set]
    total_runs = len(all_feature_sets)

    # Count selection frequency for each feature
    selection_counts = Counter(all_selections)

    # Consensus-based selection (frequency threshold)
    consensus_features = []
    feature_details = {}

    for feature in all_feature_names:
        count = selection_counts.get(feature, 0)
        frequency = count / total_runs
        if count > 0 :
            feature_details[feature] = {
                'selection_count': count,
                'selection_frequency': frequency,
                'consensus_selected': frequency >= consensus_threshold
            }

            if frequency >= consensus_threshold:
                consensus_features.append(feature)
    # Sort features by selection frequency for better reporting
    sorted_feature_details = dict(sorted(feature_details.items(), key=lambda x: x[1]['selection_frequency'], reverse=True))

    return {
        'consensus_features': consensus_features,
        'feature_details': sorted_feature_details,
    }

def innercv(X_train, y_train, model_class, model_name, hyperparams_list, inner_folds):
    """
    Perform random k-fold cross-validation on the given training data using a given model and hyperparameters.

    # Add hyperparameter columns
    It also scales the features, fits the model, and calculates key performance metrics (ROC AUC, specificity, sensitivity).
    The function returns the training data with added predictions and a summary of performance for each fold.

    Parameters:
    X_train (DataFrame): Training dataset containing the features. Predictions and probabilities are stored in this DataFrame.
    y_train (array):True labels for the training dataset
    model_class(class): The machine learning model
    model_name (str): the name of the model.
    hyperparams: hyperparameters
    k_folds (int): Number of folds

    Returns:
    data_train_with_predictions (DataFrame):The training data including the targets with predicted labels and predicted probabilities.
    summary_per_fold (DataFrame): Summary of the cross-validation metrics for each fold
    """
    # Collect scores for this hyperparameter combination
    innercv_hp = []
    random_seed = 42
    best_hp, best_scores = [],[]
    # stratified k-fold cross-validation
    skf = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=random_seed)
    selected_features = feature_selection(X_train, y_train, random_seed)
    # all_selected_features_innercv.append(selected_features)
    for inner_fold, (train_index, val_index) in enumerate(skf.split(X_train, y_train)):
        # Split dataset into k-1 folds (training set) and 1 folds (validation set)
        X_train_fold = X_train.iloc[train_index]
        X_val_fold = X_train.iloc[val_index]
        y_train_fold = y_train.iloc[train_index]
        y_val_fold = y_train.iloc[val_index]

        # Test each hyperparameter combination
        if len(selected_features) > 0:
            for hyperparams in hyperparams_list:
                # Apply feature scaling only for models that need it (like Logistic Regression)
                if model_name == 'LR':
                    # Feature Scaling with MinMaxScaler, scale features [0,1]
                    scaler = MinMaxScaler()
                    # Apply scaling to the training and validation sets
                    X_train_fold_scaled = scaler.fit_transform(X_train_fold[selected_features])
                    X_val_fold_scaled = scaler.transform(X_val_fold[selected_features])
                else:
                    # If model doesn't require scaling (e.g., Random Forest/XGBoost), use the data as it is
                    X_train_fold_scaled = X_train_fold[selected_features]
                    X_val_fold_scaled = X_val_fold[selected_features]

                # initialize the model with the selected hyperparameters
                model = model_class(**hyperparams)
                # fit the model to the training set - train the model on k-1 folds
                model.fit(X_train_fold_scaled, y_train_fold)

                # predict the labels on the 1 fold (validation fold)
                y_val_fold_pred = model.predict(X_val_fold_scaled)  # returns the predicted label
                y_val_fold_prob = model.predict_proba(X_val_fold_scaled)[:, 1]  # returns the predicted probability

                # Calculate metrics for the validation fold
                specificity = calculate_specificity(y_val_fold, y_val_fold_pred)
                sensitivity = calculate_sensitivity(y_val_fold, y_val_fold_pred)
                balanced_acc = calculate_balanced_accuracy(y_val_fold, y_val_fold_pred)
                roc_auc = roc_auc_score(y_val_fold, y_val_fold_prob)

                # Store results for this fold/hyperparameter combination
                row = {
                    'inner_fold': inner_fold,
                    'params': [hyperparams],
                    'balanced_acc': balanced_acc,
                    'specificity': specificity,
                    'sensitivity':sensitivity,
                    'roc_auc': roc_auc,
                    }
                innercv_hp.append(row)

            # model selection: best hyperparameters based on max balanced accuracy
            innercv_hp_df = pd.DataFrame(innercv_hp)

            # Create summary table with mean scores for each hyperparameter combination
            hp_summary = []
            for hp in hyperparams_list:
                hp_rows = innercv_hp_df[innercv_hp_df['params'].apply(lambda x: x[0] == hp)]

                summary_row = {
                    'params': hp,
                    'mean_balanced_acc': hp_rows['balanced_acc'].mean(),
                    'mean_specificity': hp_rows['specificity'].mean(),
                    'mean_sensitivity': hp_rows['sensitivity'].mean(),
                    'mean_roc_auc': hp_rows['roc_auc'].mean(),
                    'std_balanced_acc': hp_rows['balanced_acc'].std(),
                    'std_specificity': hp_rows['specificity'].std(),
                    'std_sensitivity': hp_rows['sensitivity'].std(),
                    'std_roc_auc': hp_rows['roc_auc'].std()
                }
                hp_summary.append(summary_row)

            hp_summary_df = pd.DataFrame(hp_summary)

            # Select hyperparameter with highest mean balanced accuracy
            best_hp_idx = hp_summary_df['mean_roc_auc'].idxmax()
            best_hp = hp_summary_df.loc[best_hp_idx, 'params']
            best_scores = {
                'roc_auc': hp_summary_df.loc[best_hp_idx, 'mean_roc_auc'],
                'balanced_acc': hp_summary_df.loc[best_hp_idx, 'mean_balanced_acc'],
                'specificity': hp_summary_df.loc[best_hp_idx, 'mean_specificity'],
                'sensitivity': hp_summary_df.loc[best_hp_idx, 'mean_sensitivity'],
            }

    return best_hp, best_scores, selected_features

def outer_evaluation(X_train, y_train, X_test, y_test, model_class, model_name, best_params):
    """
    Train final model and evaluate on outer test fold.

    Parameters:
    - X_train: Training features for outer fold
    - y_train: Training targets for outer fold
    - X_test: Test features for outer fold
    - y_test: Test targets for outer fold
    - selected_features: List of selected feature names
    - model_class: Model class
    - model_name: Model name string
    - best_params: Best hyperparameters from inner CV

    Returns:
    - performance_metrics: Dictionary with all performance metrics
    - trained_model: The trained model (for potential SHAP analysis)
    """
    # Train and evaluate based on model type
    if model_name == 'LR':
        # Apply scaling for Logistic Regression
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train final model
        final_model = model_class(**best_params)
        final_model.fit(X_train_scaled, y_train)

        # Make predictions
        y_pred_outer = final_model.predict(X_test_scaled)
        y_proba_outer = final_model.predict_proba(X_test_scaled)[:, 1]
    else:
        # For tree-based models
        final_model = model_class(**best_params)
        final_model.fit(X_train, y_train)

        # Make predictions
        y_pred_outer = final_model.predict(X_test)
        y_proba_outer = final_model.predict_proba(X_test)[:, 1]

    # Calculate all performance metrics
    balanced_acc = calculate_balanced_accuracy(y_test, y_pred_outer)
    sensitivity = calculate_sensitivity(y_test, y_pred_outer)
    specificity = calculate_specificity(y_test, y_pred_outer)
    roc_auc = roc_auc_score(y_test, y_proba_outer)
    prec = precision_score(y_test, y_pred_outer, zero_division=0)
    brier = brier_score_loss(y_test, y_proba_outer)
    y_proba_clipped = np.clip(y_proba_outer, 1e-15, 1 - 1e-15)
    logloss = log_loss(y_test, y_proba_clipped)

    performance_metrics = {
        'balanced_accuracy': balanced_acc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'roc_auc': roc_auc,
        'precision': prec,
        'brier_score': brier,
        'log_loss': logloss,
        'predictions': y_pred_outer,
        'probabilities': y_proba_outer,
        'y_test': np.array(y_test),
    }

    return performance_metrics

def results_folder(pred):
    """Return (and create if needed) Notebooks/published/Results/<pred>/."""
    full_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Results', pred)
    os.makedirs(full_path, exist_ok=True)
    return full_path

def analyze_shap_distribution(shap_values_array, feature_names):
    """
    Comprehensive SHAP analysis for each feature

    Parameters:
    shap_values_array: numpy array of SHAP values (samples x features)
    feature_names: list of feature names
    """

    # Create results dictionary
    results = {}
    # Calculate total variance across all features for proper variance explained
    total_variance = np.sum(np.var(shap_values_array, axis=0))

    for i, feature in enumerate(feature_names):
        shap_feature = shap_values_array[:, i]

        # Distribution characteristics
        stats_dict = {
            'mean_abs_shap': np.round(np.mean(np.abs(shap_feature)), 4),
            'pct_positive': np.round((np.sum(shap_feature > 0) / len(shap_feature)) * 100, 2),
            'pct_negative': np.round((np.sum(shap_feature < 0) / len(shap_feature)) * 100, 2),
            'n_zero': np.sum(shap_feature == 0),
            'var_explained': np.round((np.var(shap_feature) / total_variance) * 100, 2),
        }

        results[feature] = stats_dict
    df_results = pd.DataFrame(results).T
    df_results = df_results.sort_values('mean_abs_shap', ascending=False)
    return df_results

def shap_values(data, model_class, model_name, best_params, best_features, pred, k_folds):
    """
    Compute SHAP values for ALL validation sets using stratified k-fold CV

    Parameters:
    - data: Full dataset
    - model_class: Model class (e.g., LogisticRegression)
    - model_name: Model name string
    - best_params: Best hyperparameters from nested CV
    - best_features: Consensus features from nested CV
    - k_folds: Number of folds

    Returns:
    - fold_results: List of dictionaries containing SHAP values and data for each fold
    - all_shap_array: Combined SHAP values from all folds
    - protein_ranking: DataFrame with protein rankings based on all folds
    """
    # Prepare data
    X = data[best_features]
    y = data['target']

    # Store results for each fold
    fold_results = []
    all_shap_values = []
    all_validation_data = []
    feature_names = X.columns.tolist()

    # Single stratified k-fold
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Model-specific processing
        if model_name == 'LR':
            scaler = MinMaxScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            model = model_class(**best_params)
            model.fit(X_train_scaled, y_train)

            # SHAP for linear model
            explainer = shap.LinearExplainer(model, X_train_scaled)
            shap_vals = explainer.shap_values(X_val_scaled)

            # Store fold results
            fold_result = {
                'fold': fold + 1,
                'train_idx': train_idx,
                'val_idx': val_idx,
                'X_train': X_train,
                'X_val': X_val,
                'X_train_scaled': X_train_scaled,
                'X_val_scaled': X_val_scaled,
                'y_train': y_train,
                'y_val': y_val,
                'model': model,
                'scaler': scaler,
                'shap_values': shap_vals,
                'shap_explainer': explainer
            }

        else:
            model = model_class(**best_params)
            model.fit(X_train, y_train)

            # SHAP for tree models
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_val)

            # Store fold results
            fold_result = {
                'fold': fold + 1,
                'train_idx': train_idx,
                'val_idx': val_idx,
                'X_train': X_train,
                'X_val': X_val,
                'y_train': y_train,
                'y_val': y_val,
                'model': model,
                'shap_values': shap_vals,
                'shap_explainer': explainer
            }

        # Handle binary classification
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            # For 3D arrays (some versions of SHAP), take the positive class
            shap_vals = shap_vals[:, :, 1]

        # Update fold result with processed SHAP values
        fold_result['shap_values_processed'] = shap_vals
        fold_results.append(fold_result)

        # Store for aggregation
        all_shap_values.append(shap_vals)
        all_validation_data.append(X_val)

    # Aggregate SHAP values from ALL folds
    all_shap_array = np.vstack(all_shap_values)
    all_validation_combined = pd.concat(all_validation_data, ignore_index=True)
    # Calculate mean absolute SHAP values
    shap_analysis_results = analyze_shap_distribution(all_shap_array, feature_names)

    full_path = results_folder(pred)

    # Create comprehensive summary plot using ALL validation data
    plt.figure(figsize=(12, 8))
    shap.summary_plot(all_shap_array, all_validation_combined, show=False)
    plt.title(f"SHAP Summary - {pred}_{model_name}")
    plt.savefig(f"{full_path}/{pred}_{model_name}_shap_.png", dpi=300, bbox_inches='tight')
    plt.close()

    return shap_analysis_results

def select_final_hyperparameters(results_df):
    """
    Select final hyperparameters from nested CV results.

    Parameters:
    results_df: DataFrame with columns 'outer_fold', 'model_name', 'best_inner_hp'

    Returns:
    dict: Selected hyperparameters
    """
    # Filter out missing values
    valid_results = results_df[results_df['best_inner_hp'].notna()].copy()

    # Convert hyperparameter dicts to strings for counting
    valid_results['hp_string'] = valid_results['best_inner_hp'].apply(lambda x: str(x))

    # Count how many times each hyperparameter set was selected
    hp_counts = valid_results['hp_string'].value_counts()

    # Get the most frequent hyperparameter set(s)
    max_count = hp_counts.max()
    most_frequent_hps = hp_counts[hp_counts == max_count]

    # Scenario 1: Clear winner (only one HP set has max count)
    if len(most_frequent_hps) == 1:
        selected_hp_string = most_frequent_hps.index[0]
        # Convert back to dict
        selected_hp = valid_results[valid_results['hp_string'] == selected_hp_string]['best_inner_hp'].iloc[0]
        print(f"Clear winner: {selected_hp} (selected in {max_count}/{len(valid_results)} folds)")
        return selected_hp

    # Scenario 2: Tie between multiple HP sets
    else:
        print(f"Tie detected between {len(most_frequent_hps)} hyperparameter sets")

        # For tied HPs, calculate average performance across folds where they were selected
        tied_hp_performance = {}

        for hp_string in most_frequent_hps.index:
            # Get the actual hyperparameter dict
            hp_dict = valid_results[valid_results['hp_string'] == hp_string]['best_inner_hp'].iloc[0]

            # Get outer scores for folds where this HP was selected
            folds_with_hp = valid_results[valid_results['hp_string'] == hp_string]['outer_fold'].values

            # Calculate mean balanced accuracy for these folds
            scores = []
            for fold in folds_with_hp:
                fold_data = results_df[results_df['outer_fold'] == fold]
                if len(fold_data) > 0:
                    score = fold_data['outer_balanced_accuracy'].iloc[0]
                    if not pd.isna(score):
                        scores.append(score)

            if scores:
                tied_hp_performance[hp_string] = {
                    'mean_score': np.mean(scores),
                    'hp_dict': hp_dict
                }

        # Select HP with best average performance
        if tied_hp_performance:
            best_hp_string = max(tied_hp_performance, key=lambda x: tied_hp_performance[x]['mean_score'])
            best_hp = tied_hp_performance[best_hp_string]['hp_dict']
            best_score = tied_hp_performance[best_hp_string]['mean_score']
            print(f"Tie-breaker: Selected {best_hp} with avg score {best_score:.4f}")
            return best_hp

        # If still tied or no scores available, select the first one
        else:
            selected_hp_string = most_frequent_hps.index[0]
            selected_hp = valid_results[valid_results['hp_string'] == selected_hp_string]['best_inner_hp'].iloc[0]
            print(f"Defaulting to first tied HP: {selected_hp}")
            return selected_hp

def nestedCV(data, model_class, model_name, hyperparams_list, outer_folds, outer_repeats, inner_folds,  consensus_threshold, pred, random_seed=42, run_shap=True):
    X = data.drop('target', axis=1)
    y = data['target']

    all_feature_sets = []  # Track feature sets across all repeats for stability
    outer_fold_results = []
    pooled_y_true = []  # For pooled calibration metrics
    pooled_y_prob = []

    for outer_repeat in range(outer_repeats):
        current_seed = random_seed + outer_repeat * 100
        repeat_feature_sets = []  # Feature sets for this repeat

        # Outer Cross-Validation Loop
        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=current_seed)
        for outer_fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
            print(f"Outer CV - repeat {outer_repeat + 1} - fold {outer_fold + 1}")

            # Data splitting for outer fold
            X_train_outer = X.iloc[train_idx]
            y_train_outer = y.iloc[train_idx]
            X_test_outer = X.iloc[test_idx]
            y_test_outer = y.iloc[test_idx]

            # Inner cross-validation for hyperparameter tuning with selected features
            best_inner_hp, best_inner_scores, best_inner_features = innercv(X_train_outer, y_train_outer, model_class, model_name, hyperparams_list, inner_folds)

            if len(best_inner_features) > 0:
                repeat_feature_sets.append(best_inner_features)

                # Outer fold evaluation
                performance_metrics = outer_evaluation(
                    X_train_outer[best_inner_features], y_train_outer,
                    X_test_outer[best_inner_features], y_test_outer,
                    model_class, model_name, best_inner_hp)

                print(f"Results Outer CV - repeat {outer_repeat + 1} - fold {outer_fold + 1}: Best features {best_inner_features}")

                # Pool predictions for calibration metrics
                pooled_y_true.extend(performance_metrics['y_test'])
                pooled_y_prob.extend(performance_metrics['probabilities'])

                outer_fold_result = {
                    'outer_repeat': outer_repeat + 1,
                    'outer_fold': outer_fold + 1,
                    'model_name': model_name,
                    'selected_features': best_inner_features,
                    'best_inner_hp': best_inner_hp,
                    'outer_balanced_accuracy': performance_metrics['balanced_accuracy'],
                    'outer_sensitivity': performance_metrics['sensitivity'],
                    'outer_specificity': performance_metrics['specificity'],
                    'outer_roc_auc': performance_metrics['roc_auc'],
                    'outer_precision': performance_metrics['precision'],
                    'outer_brier_score': performance_metrics['brier_score'],
                    'outer_log_loss': performance_metrics['log_loss'],
                    'best_inner_cv_score': best_inner_scores['balanced_acc'],
                    'train_samples': len(X_train_outer),
                    'test_samples': len(X_test_outer)
                }
                outer_fold_results.append(outer_fold_result)
        # Store feature sets from this repeat
        all_feature_sets.extend(repeat_feature_sets)

    # Final consensus analysis using ALL feature sets
    print(f"\nFinal consensus analysis using {len(all_feature_sets)} feature sets from {outer_repeat + 1} repeats")
    final_consensus = analyze_feature_consensus(all_feature_sets, list(X.columns), consensus_threshold)
    best_outer_features = final_consensus['consensus_features']
    print(f"Consensus threshold: {consensus_threshold} ({consensus_threshold*100}%)")
    print(f"Features meeting consensus threshold: {best_outer_features}")

    # Rest of your existing code for calculating summary statistics...
    outer_fold_results_summary = pd.DataFrame(outer_fold_results)
    best_outer_hp = select_final_hyperparameters(outer_fold_results_summary)

    # Compute pooled calibration metrics (Option 1 from spec)
    pooled_y_true_arr = np.array(pooled_y_true)
    pooled_y_prob_arr = np.array(pooled_y_prob)
    pooled_brier = brier_score_loss(pooled_y_true_arr, pooled_y_prob_arr)
    pooled_y_prob_clipped = np.clip(pooled_y_prob_arr, 1e-15, 1 - 1e-15)
    pooled_logloss = log_loss(pooled_y_true_arr, pooled_y_prob_clipped)
    pooled_ece, pooled_mce = compute_ece_mce(pooled_y_true_arr, pooled_y_prob_arr)

    # No-skill Brier score: Brier score of a model that always predicts the class prevalence
    prevalence = float(pooled_y_true_arr.mean())
    no_skill_brier = round(prevalence * (1 - prevalence), 2)

    def _fmt(col):
        """Format a metric column as 'mean ± std [ci_low, ci_high]'."""
        vals = outer_fold_results_summary[col].tolist()
        mean = round(float(np.mean(vals)), 2)
        std = round(float(np.std(vals, ddof=1)), 2)
        ci = bootstrap_confidence_interval(vals)
        return f"{mean:.2f} ± {std:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"

    # Calculate overall performance statistics
    nestedCV_results = pd.DataFrame([{
        'Model': model_name,
        'stable_features': best_outer_features,
        'consensus_details': final_consensus['feature_details'],
        'consensus_threshold': consensus_threshold,
        'nested_repeats': outer_repeats,
        'inner_folds': inner_folds,
        'outer_folds': outer_folds,
        'roc_auc': _fmt('outer_roc_auc'),
        'sensitivity': _fmt('outer_sensitivity'),
        'specificity': _fmt('outer_specificity'),
        'balanced_accuracy': _fmt('outer_balanced_accuracy'),
        'precision': _fmt('outer_precision'),
        'pooled_brier_score': round(float(pooled_brier), 2),
        'no_skill_brier_score': no_skill_brier,
        'pooled_log_loss': round(float(pooled_logloss), 2),
        'pooled_ece': round(float(pooled_ece), 2),
        'pooled_mce': round(float(pooled_mce), 2),
        'best_params': [best_outer_hp],
    }])
    ba_mean = round(float(outer_fold_results_summary['outer_balanced_accuracy'].mean()), 2)
    ba_std = round(float(outer_fold_results_summary['outer_balanced_accuracy'].std()), 2)
    auc_mean = round(float(outer_fold_results_summary['outer_roc_auc'].mean()), 2)
    auc_std = round(float(outer_fold_results_summary['outer_roc_auc'].std()), 2)
    print(f"Balanced Accuracy: {ba_mean} ± {ba_std}, ROC AUC: {auc_mean} ± {auc_std}")

    # Run SHAP analysis with consensus features (only when requested)
    if run_shap and len(best_outer_features) > 0:
        shap_df = shap_values(data, model_class, model_name, best_outer_hp, best_outer_features, pred, outer_folds)
        freq_map = {
            feat: int(round(details['selection_frequency'] * 100))
            for feat, details in final_consensus['feature_details'].items()
            if feat in best_outer_features
        }
        shap_df['selection_frequency_pct'] = shap_df.index.map(freq_map)
    else:
        shap_df = pd.DataFrame()
    return nestedCV_results, shap_df

def logistic_regression(df, outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=True):
    """
    Perform hyperparameter tuning and model evaluation for Logistic Regression.
    """
    lr_params = [
        # L1 regularization (feature selection)
        {'C': 0.1, 'penalty': 'l1', 'solver': 'saga', 'max_iter': 2000, 'class_weight': 'balanced'},
        {'C': 1.0, 'penalty': 'l1', 'solver': 'saga', 'max_iter': 2000, 'class_weight': 'balanced'},
        {'C': 10,  'penalty': 'l1', 'solver': 'saga', 'max_iter': 2000, 'class_weight': 'balanced'},

        # L2 regularization (shrinkage)
        {'C': 0.1, 'penalty': 'l2', 'solver': 'lbfgs', 'max_iter': 2000, 'class_weight': 'balanced'},
        {'C': 1.0, 'penalty': 'l2', 'solver': 'lbfgs', 'max_iter': 2000, 'class_weight': 'balanced'},
        {'C': 10,  'penalty': 'l2', 'solver': 'lbfgs', 'max_iter': 2000, 'class_weight': 'balanced'},
    ]
    print(f'LR repeated stratified nested CV with {len(lr_params)} hyperparameter combinations {outer_repeats}x{outer_folds} outer folds and {inner_folds} inner folds')
    lr_nestedCV_results, lr_shap = nestedCV(df, LogisticRegression, 'LR', lr_params, outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=run_shap)
    return lr_nestedCV_results, lr_shap

def random_forest(df,  outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=True):

    # Get dynamic CPU count
    n_jobs = get_optimal_n_jobs()

    rf_params = [
        {'n_estimators': n, 'max_depth': d, 'min_samples_leaf': l,
         'criterion': 'gini', 'max_features': 'sqrt', 'class_weight': 'balanced',
         'min_samples_split': 2, 'random_state': 7, 'n_jobs': n_jobs}  # Dynamic!
        for n, d, l in [(100, 3, 3), (100, 3, 5), (100, None, 3), (100, None, 5)]
    ]
    print('Random Forest')
    rf_nestedCV_results, rf_shap = nestedCV(df, RandomForestClassifier, 'RF', rf_params, outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=run_shap)
    return rf_nestedCV_results, rf_shap

def xgboost(df,  outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=True):
    # Calculate class imbalance ratio
    neg_count = (df['target'] == 0).sum()
    pos_count = (df['target'] == 1).sum()
    scale_pos_weight = neg_count / pos_count
    # Dynamic CPU detection
    n_jobs = get_optimal_n_jobs()

    xgb_params = [
        # Conservative baseline - prevent overfitting
        {'n_estimators': 100, 'max_depth': 2, 'learning_rate': 0.1, 'reg_alpha': 0, 'reg_lambda': 1},
        # Slightly more complex
        {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1, 'reg_alpha': 0, 'reg_lambda': 1},
        # More estimators with conservative depth
        {'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.1, 'reg_alpha': 0, 'reg_lambda': 1},
        # Slower learning with more regularization
        {'n_estimators': 150, 'max_depth': 2, 'learning_rate': 0.05, 'reg_alpha': 0.1, 'reg_lambda': 2},
        # Test L1 regularization (feature selection)
        {'n_estimators': 100, 'max_depth': 2, 'learning_rate': 0.1, 'reg_alpha': 0.1, 'reg_lambda': 1},
        # Balanced approach
        {'n_estimators': 150, 'max_depth': 3, 'learning_rate': 0.05, 'reg_alpha': 0.05, 'reg_lambda': 1.5},
    ]
    # Add fixed parameters to each combination
    for params in xgb_params:
        params.update({
            'n_jobs': n_jobs,  # Dynamic!
            'booster': 'gbtree',
            'use_label_encoder': False,
            'objective': 'binary:logistic',
            'scale_pos_weight': scale_pos_weight,
            'random_state': 42
        })

    xgb_nestedCV_results, xgb_shap = nestedCV(df, XGBClassifier, 'XGB', xgb_params, outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=run_shap)
    return xgb_nestedCV_results, xgb_shap

def main_nestedCV(df, outer_folds, outer_repeats, inner_folds, pred, top_proteins_spec=5):
    """
    Run all three algorithms (LR, RF, XGB) and save results to a single Excel file
    with one sheet per algorithm.
    """
    p = df.shape[1] - 1
    q = int(df.shape[0] / 10)
    E_V = 1
    consensus_threshold = calculate_stability_threshold(p, q, E_V)
    print(f"Feature consensus threshold: {consensus_threshold}")

    full_path = results_folder(pred)
    excel_path = f"{full_path}/{pred}_nestedCV_results.xlsx"

    all_results = {}

    # Run all three models without SHAP
    lr_results,  _ = logistic_regression(df, outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=False)
    rf_results,  _ = random_forest(df,       outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=False)
    xgb_results, _ = xgboost(df,             outer_folds, outer_repeats, inner_folds, consensus_threshold, pred, run_shap=False)
    all_results = {'LR': lr_results, 'RF': rf_results, 'XGB': xgb_results}

    # Write nested CV results — one sheet per algorithm
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        for algo_name, result_df in all_results.items():
            result_df.to_excel(writer, sheet_name=algo_name, index=False)
    print(f"\nResults saved to {excel_path}")

    # Find best model by mean ROC AUC and run SHAP only for that model
    def _mean_auc(result_df):
        return float(result_df['roc_auc'].iloc[0].split(' ')[0])

    best_name = max(all_results, key=lambda k: _mean_auc(all_results[k]))
    best_result = all_results[best_name]
    best_features = best_result['stable_features'].iloc[0]
    best_params   = best_result['best_params'].iloc[0][0]

    model_class_map = {
        'LR':  LogisticRegression,
        'RF':  RandomForestClassifier,
        'XGB': XGBClassifier,
    }

    print(f"\nBest model by ROC AUC: {best_name} ({_mean_auc(best_result):.2f})")

    if isinstance(best_features, list) and len(best_features) > 0:
        shap_df = shap_values(df, model_class_map[best_name], best_name,
                              best_params, best_features, pred, outer_folds)
        shap_excel_path = f"{full_path}/{pred}_shap_analysis.xlsx"
        with pd.ExcelWriter(shap_excel_path, engine='openpyxl') as writer:
            shap_df.to_excel(writer, sheet_name=best_name, index=True)
        print(f"SHAP analysis saved to {shap_excel_path}")
    else:
        print(f"No stable features for {best_name} — SHAP analysis skipped.")

    return pd.concat(all_results.values(), ignore_index=True)
