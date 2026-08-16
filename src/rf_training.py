import pandas as pd
import numpy as np
from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    cross_val_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    matthews_corrcoef,
    make_scorer,
)
from sklearn.inspection import permutation_importance
from joblib import dump

df = pd.read_csv('../data/data.csv')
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
y = df[class_col]

random_state=100

X.replace([np.inf, -np.inf], np.nan, inplace=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=random_state
)

rf_model = RandomForestClassifier(
    n_estimators=250,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=random_state
)

# Metrics

k = 5
n_repeats = 10

mcc_scorer = make_scorer(matthews_corrcoef)

cv = RepeatedStratifiedKFold(
    n_splits=k,
    n_repeats=n_repeats,
    random_state=random_state)

cv_mcc_scores = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv=cv,
    scoring=mcc_scorer,
    n_jobs=1
)

repeat_mcc_means = cv_mcc_scores.reshape(n_repeats, k).mean(axis=1)

fold_interval_low, fold_interval_high = np.percentile(
    cv_mcc_scores,
    [2.5, 97.5]
    )

metrics_report = []

metrics_report.append('Repeated Stratified K-Fold Cross-Validation')
metrics_report.append(
    f'Configuration: {k} folds × {n_repeats} repeats '
    f'= {k * n_repeats} MCC scores'
)
metrics_report.append('')
metrics_report.append(
    f'Fold MCC Scores: {np.array2string(cv_mcc_scores, precision=3)}'
)
metrics_report.append('')
metrics_report.append('MCC Stability Summary:')
metrics_report.append(f'Mean fold MCC: {cv_mcc_scores.mean():.4f}')
metrics_report.append(f'Median fold MCC: {np.median(cv_mcc_scores):.4f}')
metrics_report.append(f'Fold MCC SD: {cv_mcc_scores.std(ddof=1):.4f}')
metrics_report.append(f'Minimum fold MCC: {cv_mcc_scores.min():.4f}')
metrics_report.append(f'Maximum fold MCC: {cv_mcc_scores.max():.4f}')
metrics_report.append(
    f'Fold MCC empirical 95% range: '
    f'[{fold_interval_low:.4f}, {fold_interval_high:.4f}]'
)
metrics_report.append('')
metrics_report.append(
    f'Repeat-level mean MCC scores: '
    f'{np.array2string(repeat_mcc_means, precision=3)}'
)
metrics_report.append(
    f'Mean MCC across repeats: {repeat_mcc_means.mean():.4f}'
)
metrics_report.append(
    f'SD of repeat-level mean MCC: {repeat_mcc_means.std(ddof=1):.4f}'
)
metrics_report.append(
    f'Repeat-mean MCC range: '
    f'[{repeat_mcc_means.min():.4f}, {repeat_mcc_means.max():.4f}]'
)

rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

metrics_report.append('')
metrics_report.append(f'MCC: {matthews_corrcoef(y_test, y_pred)}')

metrics_report.append('')
metrics_report.append(
    f'Final Test Set Accuracy: '
    f'{accuracy_score(y_test, y_pred)}'
    )
metrics_report.append('')
metrics_report.append('Classification Report:')
metrics_report.append(classification_report(y_test, y_pred))

permutation_result = permutation_importance(
    estimator=rf_model,
    X=X_test,
    y=y_test,
    scoring=mcc_scorer,
    n_repeats=50,
    random_state=random_state,
    n_jobs=-1
)

permutation_importance = (
    pd.DataFrame({
        'feature': X_test.columns,
        'importance_mean': permutation_result.importances_mean,
        'importance_std': permutation_result.importances_std,
    })
    .sort_values('importance_mean', ascending=False)
    .reset_index(drop=True)
)

metrics_report.append('Feature Importances:')
metrics_report.append(str(permutation_importance))

dump(rf_model, '../models/rf_model.joblib')
with open('../models/rf_metrics.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(metrics_report))
