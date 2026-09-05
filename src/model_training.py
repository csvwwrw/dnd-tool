import pandas as pd
import numpy as np
from joblib import dump

from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    matthews_corrcoef,
    make_scorer,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

RANDOM_STATE = 100 # default 100
TEST_SIZE = 0.2 # default 0.2
K = 5 # default 5
N_REPEATS = 10 # default 10

DATASET_FILENAME = '../data/data.csv'

MODEL_TYPE = 'hgb'  # 'rf' for Random Forest, 'logreg' for Logistic Regression

def train_test_split_data(filename: str, test_size: float):
    df = pd.read_csv(filename)
    df = df.drop('temp_C', axis=1)
    df = df.rename(
        columns={
            col: col.replace('_seq', '_dg')
            for col in df.columns
            if col.endswith('_seq')
        }
    )

    class_col = 'class_2'

    X = df.drop(columns=[class_col])
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    y = df[class_col]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE
    )

def build_model(model_type: str):
    if model_type == 'hgb':
        return HistGradientBoostingClassifier(
            max_iter=250,
            random_state=RANDOM_STATE,
        )

    elif model_type == 'rf':
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE
        )

    elif model_type == 'logreg':
        return Pipeline([
            (
                'imputer',
                SimpleImputer(
                    strategy='median',
                    add_indicator=True
                ),
            ),
            (
                'scaler',
                StandardScaler()
            ),
            (
                'logistic_regression',
                LogisticRegression(
                    max_iter=5000,
                    random_state=RANDOM_STATE
                ),
            ),
        ])

    else:
        raise ValueError('Invalid model type: must be "hgb" or "rf" or "logreg".')



def evaluate_model_and_prep_report(
        model: HistGradientBoostingClassifier | RandomForestClassifier | LogisticRegression,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series
):
    mcc_scorer = make_scorer(matthews_corrcoef)

    cv = RepeatedStratifiedKFold(
        n_splits=K,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE
    )

    cv_mcc_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=mcc_scorer,
        n_jobs=-1
    )

    repeat_mcc_means = cv_mcc_scores.reshape(
        N_REPEATS,
        K
    ).mean(axis=1)

    fold_interval_low, fold_interval_high = np.percentile(
        cv_mcc_scores,
        (2.5, 97.5)
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    permutation_result = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring=mcc_scorer,
        n_repeats=50,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    permutation_imp = (
        pd.DataFrame({
            'feature': X_test.columns,
            'importance_mean': permutation_result.importances_mean,
            'importance_std': permutation_result.importances_std,
        })
        .sort_values('importance_mean', ascending=False)
        .reset_index(drop=True)
    )

    metrics_report = [
        'Repeated Stratified K-Fold Cross-Validation',
        f'Configuration: {K} folds × {N_REPEATS} repeats = {K * N_REPEATS} MCC scores',
        '',
        f'Fold MCC Scores: {np.array2string(cv_mcc_scores, precision=3)}',
        '',
        'MCC Stability Summary:',
        f'Mean fold MCC: {cv_mcc_scores.mean():.4f}',
        f'Median fold MCC: {np.median(cv_mcc_scores):.4f}',
        f'Fold MCC SD: {cv_mcc_scores.std(ddof=1):.4f}',
        f'Minimum fold MCC: {cv_mcc_scores.min():.4f}',
        f'Maximum fold MCC: {cv_mcc_scores.max():.4f}',
        f'Fold MCC empirical 95% range: [{fold_interval_low:.4f}, {fold_interval_high:.4f}]',
        '',
        f'Repeat-level mean MCC scores:'
        f'{np.array2string(repeat_mcc_means, precision=3)}',
        f'Mean MCC across repeats: {repeat_mcc_means.mean():.4f}',
        f'SD of repeat-level mean MCC: {repeat_mcc_means.std(ddof=1):.4f}',
        f'Repeat-mean MCC range: [{repeat_mcc_means.min():.4f}, {repeat_mcc_means.max():.4f}]',
        '',
        f'MCC: {matthews_corrcoef(y_test, y_pred)}',
        '',
        f'Final Test Set Accuracy: {accuracy_score(y_test, y_pred)}',
        '',
        'Classification Report:', classification_report(y_test, y_pred),
        '',
        'Feature Importances:',
        f'{str(permutation_imp)}'
    ]

    return metrics_report, model

X_train, X_test, y_train, y_test = train_test_split_data(DATASET_FILENAME, TEST_SIZE)
model = build_model(MODEL_TYPE)
metrics_report, model = evaluate_model_and_prep_report(
    model, X_train, X_test, y_train, y_test
)

with open(f'../models/{MODEL_TYPE}_metrics.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(metrics_report))
dump(model, f'../models/{MODEL_TYPE}_model.joblib')

