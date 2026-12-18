import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut
from threadpoolctl import threadpool_limits
from tqdm import tqdm
import sys


ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 100


def load_data(path):
    df = pd.read_csv(path)

    if "class_2" not in df.columns:
        raise ValueError("Missing target column: class_2")

    target = pd.to_numeric(df["class_2"], errors="raise")

    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("class_2 must contain only non-missing 0/1 values")

    y = target.astype(int).reset_index(drop=True)

    if y.value_counts().reindex([0, 1], fill_value=0).min() < 2:
        raise ValueError("LOOCV requires at least two samples per class here")

    X = df.drop(columns=["class_2", "temp_C"]).copy()
    X = X.rename(
        columns={
            col: col.replace("_seq", "_dg")
            for col in X.columns
            if col.endswith("_seq")
        }
    )

    if not X.columns.is_unique:
        raise ValueError("Duplicate feature names after renaming")

    X = X.apply(pd.to_numeric, errors="raise").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.reset_index(drop=True)

    return X, y


def build_model():
    return HistGradientBoostingClassifier(
        max_iter=250,
        random_state=RANDOM_STATE,
        early_stopping=False,
        categorical_features=None,
    )


def feature_groups(X):
    # dropna=False keeps structural missing values in grouping keys.
    return (
        X.groupby(list(X.columns), dropna=False, sort=False)
        .ngroup()
        .to_numpy(dtype=int)
    )


def calculate_metrics(y, pred, proba):
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc_pooled_oof": float(roc_auc_score(y, proba)),
        "average_precision_pooled_oof": float(
            average_precision_score(y, proba)
        ),
        "log_loss": float(log_loss(y, proba, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_cv(X, y, mode):
    n = len(y)
    groups = feature_groups(X)

    if mode == "loo":
        splitter = LeaveOneOut()
        splits = splitter.split(X, y)
        n_splits = n
    else:
        splitter = LeaveOneGroupOut()
        splits = splitter.split(X, y, groups=groups)
        n_splits = splitter.get_n_splits(groups=groups)

    pred = np.full(n, -1, dtype=int)
    proba = np.full(n, np.nan)
    baseline_pred = np.full(n, -1, dtype=int)
    baseline_proba = np.full(n, np.nan)
    fold_ids = np.full(n, -1, dtype=int)
    seen = np.zeros(n, dtype=int)

    with threadpool_limits(limits=1):
        for fold, (train_idx, test_idx) in enumerate(
            tqdm(splits, total=n_splits, desc=mode),
            start=1,
        ):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]

            if y_train.nunique() != 2:
                raise ValueError(
                    f"Fold {fold}: training set contains only one class"
                )

            model = build_model()
            model.fit(X_train, y_train)

            class_1_col = int(np.flatnonzero(model.classes_ == 1)[0])
            pred[test_idx] = model.predict(X_test)
            proba[test_idx] = model.predict_proba(X_test)[:, class_1_col]

            prevalence = float(y_train.mean())
            baseline_proba[test_idx] = prevalence
            baseline_pred[test_idx] = int(prevalence > 0.5)

            fold_ids[test_idx] = fold
            seen[test_idx] += 1

    if not np.all(seen == 1):
        raise RuntimeError("Each row must be tested exactly once")

    if not np.isfinite(proba).all():
        raise RuntimeError("Missing or non-finite OOF probabilities")

    group_sizes = pd.Series(groups).value_counts()
    conflicts = (
        pd.DataFrame({"group": groups, "target": y.to_numpy()})
        .groupby("group")["target"]
        .nunique()
    )

    results = pd.DataFrame({
        "row_id": np.arange(n),
        "fold": fold_ids,
        "feature_group": groups,
        "feature_group_size": pd.Series(groups).map(group_sizes).to_numpy(),
        "y_true": y.to_numpy(),
        "y_pred": pred,
        "p_class_1": proba,
        "correct": pred == y.to_numpy(),
        "baseline_pred": baseline_pred,
        "baseline_p_class_1": baseline_proba,
    })

    report = {
        "mode": mode,
        "n_samples": n,
        "n_features": X.shape[1],
        "n_folds": n_splits,
        "class_counts": {
            str(k): int(v) for k, v in y.value_counts().sort_index().items()
        },
        "n_unique_feature_patterns": int(len(group_sizes)),
        "rows_in_repeated_feature_patterns": int(
            group_sizes[group_sizes > 1].sum()
        ),
        "feature_patterns_with_conflicting_labels": int(
            (conflicts > 1).sum()
        ),
        "features": X.columns.tolist(),
        "model_params": build_model().get_params(),
        "sklearn_version": sklearn.__version__,
        "hgb": calculate_metrics(y, pred, proba),
        "baseline": calculate_metrics(y, baseline_pred, baseline_proba),
        "classification_report": classification_report(
            y,
            pred,
            labels=[0, 1],
            output_dict=True,
            zero_division=0,
        ),
        "interpretation": (
            "Metrics use pooled out-of-fold predictions. "
            "They are not mean per-fold MCC/AUC values. "
            "Feature grouping does not guarantee sequence-level independence."
        ),
    }

    return results, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "data.csv",
    )
    parser.add_argument(
        "--mode",
        choices=["loo", "feature-group"],
        default="loo",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "models" / "validation",
    )
    args = parser.parse_args()

    X, y = load_data(args.data)
    results, report = run_cv(X, y, args.mode)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"hgb_{args.mode}"

    predictions_path = args.output_dir / f"{prefix}_predictions.csv"
    metrics_path = args.output_dir / f"{prefix}_metrics.json"

    results.to_csv(predictions_path, index=False)
    metrics_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    print(json.dumps(report["hgb"], indent=2))
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    for mode in ["loo", "feature-group"]:
        sys.argv = ["loo.py", "--mode", mode]
        main()