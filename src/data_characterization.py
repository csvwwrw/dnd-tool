import pandas as pd
import numpy as np
from scipy.stats import pointbiserialr, chi2_contingency

raw_data = pd.read_csv('../data/raw_data.csv')
data = pd.read_csv('../data/data.csv')

class_col = 'class_2'

report = []

report.append('')

lines = []

def add(lines, text=""):
    lines.append(str(text))

add(lines, 'ROW/COLUMN DATA')
add(
    lines,
    f'Raw Data: n_rows={len(raw_data)}; n_columns={raw_data.shape[1]}'
)
add(
    lines,
    f'Processed Data: n_rows={len(data)}; n_columns={data.shape[1]}; predictors={data.shape[1]-1}; target={class_col}'
)
add(lines,
    f'Row alignment (same row count): {len(raw_data) == len(data)}'
 )
add(lines, '')

for data_type, df in [('RAW', raw_data), ('PROCESSED', data)]:
    add(lines, f'{data_type} SCHEMA')

    schema = pd.DataFrame(
        {
            'variable': df.columns,
            'dtype': [str(x) for x in df.dtypes],
            'n_missing': df.isna().sum().values,
            'missing_%': (100 * df.isna().mean()).values,
            'n_unique': df.nunique(dropna=False).values
        }
    )

    add(lines, schema.to_string(index=False, na_rep='NA'))

    add(
        lines,
        f'Duplicate rows: {df.duplicated().sum()} '
        f'({100 * df.duplicated().mean():.2f}%)'
    )

    add(lines, 'Missingness patterns (all columns; n >= 1):')

    patt = (
        df.isna()
        .astype(int)
        .astype(str)
        .agg(''.join, axis=1)
        .value_counts()
        .rename_axis('pattern_1=missing')
        .reset_index(name='n')
    )

    patt['percent'] = 100 * patt['n'] / len(df)

    add(lines, patt.to_string(index=False, na_rep='NA'))
    add(lines, '')

    rows = []

    num = df.select_dtypes(include=np.number).columns.tolist()

    if data_type == 'PROCESSED':
        num = [c for c in num if c != 'class_2']

    cat = [c for c in df.columns if c not in num]

    add(lines, f'{data_type} NUMERIC VARIABLES')

    for c in num:
        x = pd.to_numeric(
            df[c],
            errors='coerce'
        ).replace([np.inf, -np.inf], np.nan)

        q1, q3 = x.quantile([.25, .75])
        iqr = q3 - q1

        if x.nunique() >= 10 and iqr > 0:
            tukey_outliers = (
                (x < q1 - 1.5 * iqr) |
                (x > q3 + 1.5 * iqr)
            ).sum()
        else:
            tukey_outliers = np.nan

        rows.append([
            c,
            x.notna().sum(),
            x.isna().sum(),
            x.mean(),
            x.std(ddof=1),
            x.min(),
            q1,
            x.median(),
            q3,
            x.max(),
            iqr,
            tukey_outliers,
            x.nunique()
        ])

    num_sum = pd.DataFrame(
        rows,
        columns=[
            'variable',
            'n_nonmissing',
            'n_missing',
            'mean',
            'sd',
            'min',
            'q25',
            'median',
            'q75',
            'max',
            'IQR',
            'Tukey_outliers',
            'n_unique'
        ]
    )

    add(lines, num_sum.to_string(index=False, na_rep='NA'))
    add(lines, '')

seq_cols = [c for c in raw_data.columns if c.endswith('_seq')]
seq_rows = []
for c in seq_cols:
    s = raw_data[c].dropna().astype(str).str.upper()
    invalid = (~s.str.fullmatch('[ACGT]+', na=False)).sum()
    length = s.str.len()
    seq_rows.append([c, len(s), s.nunique(), s.duplicated().sum(), invalid,
                     length.min(), length.median(), length.mean(), length.max()])
add(lines, 'RAW SEQUENCE QUALITY')
add(lines, pd.DataFrame(seq_rows, columns=[
    'sequence_variable',
    'n_nonmissing',
    'n_unique',
    'duplicate_nonmissing',
    'invalid_ACGT',
    'length_min',
    'length_median',
    'length_mean','length_max'
    ]).to_string(index=False, na_rep='NA'))
add(lines, '')

add(lines, "CLASS DISTRIBUTION")
tc = data[class_col].value_counts(dropna=False).sort_index().rename_axis(class_col).reset_index(name='n')
tc['percent'] = 100 * tc['n'] / len(data)
add(lines, tc.to_string(index=False, na_rep='NA'))
add(lines, '')

binary_cols = [c for c in data.columns if c != class_col and set(data[c].dropna().unique()).issubset({True, False, 0, 1})]
add(lines, 'PROCESSED BINARY/DESIGN PREDICTORS')
parts = []
for c in binary_cols:
    z = data[c].fillna('<MISSING>').astype(str).value_counts(dropna=False)
    parts.append(pd.DataFrame({
        'variable': c,
        'level': z.index,
        'n': z.values,
        'percent': 100 * z.values / len(df)
    }))
cat_sum = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
add(lines, cat_sum.to_string(index=False, na_rep='NA'))
for group_name, cols in {
        'sensor': ['sensor_Binary', 'sensor_DNM'],
        'core': ['core_DNAzyme', 'core_G-quadruplex'],
        'analyte': ['analyte_amplicon', 'analyte_dsDNA', 'analyte_ssDNA']
    }.items():
    cols = [c for c in cols if c in data]
    if cols:
        sums = data[cols].astype(int).sum(axis=1)
        add(lines, f'One-hot check {group_name}: columns={cols}; sum=0: {(sums==0).sum()}; sum=1: {(sums==1).sum()}; sum>1: {(sums>1).sum()}')
add(lines, '')

feature_cols = [c for c in data.columns if c != class_col]
pattern = data[feature_cols].copy().replace([np.inf, -np.inf], np.nan)
pattern = pattern.fillna('<NA>').astype(str).agg('|'.join, axis=1)
g = pd.DataFrame({'pattern': pattern, 'target': data[class_col]}).groupby('pattern')['target'].agg(n='size', n_target_levels='nunique')
add(lines, 'REPLICATION, CONFLICTS, AND LEAKAGE-RELEVANT STRUCTURE')
add(lines, f'Unique processed feature patterns: {len(g)}')
add(lines, f"Rows in repeated feature patterns: {int(g.loc[g.n>1, 'n'].sum())}")
add(lines, f'Repeated patterns: {int((g.n>1).sum())}')
add(lines, f'Patterns with conflicting labels: {int((g.n_target_levels>1).sum())}')
add(lines, f"Rows in label-conflicting patterns: {int(g.loc[g.n_target_levels>1, 'n'].sum())}")
add(lines, f'Largest pattern multiplicity: {int(g.n.max())}')
for gc in [c for c in [
        'whole_seq', 'sensor_ref', 'results_ref'
    ] if c in raw_data.columns]:
    sizes = raw_data[gc].fillna('<MISSING>').astype(str).value_counts()
    add(lines, f'Raw grouping variable {gc}: groups={len(sizes)}; groups_n_ge_2={(sizes>=2).sum()}; largest_group={sizes.max()}')
add(lines, '')

assoc = []
pnum = data.select_dtypes(include=np.number).columns.drop(class_col).tolist()
y = data[class_col]
for c in pnum:
    x = pd.to_numeric(data[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    keep = x.notna()
    if keep.sum() > 2 and y[keep].nunique() == 2 and x[keep].nunique() > 1:
        r, p = pointbiserialr(y[keep], x[keep])
    else:
        r, p = np.nan, np.nan
    assoc.append([c, 'point-biserial r', keep.sum(), r, p])

def cramers_v(x, y):
    ct = pd.crosstab(x, y, dropna=False)
    if min(ct.shape) < 2:
        return np.nan, 0, ct
    chi2, p, _, _ = chi2_contingency(ct, correction=False)
    n = ct.to_numpy().sum()
    phi2 = chi2 / n
    r, k = ct.shape
    phi2corr = max(0, phi2 - (k - 1) * (r - 1) / max(n - 1, 1))
    rcorr = r - (r - 1) ** 2 / max(n - 1, 1)
    kcorr = k - (k - 1) ** 2 / max(n - 1, 1)
    return np.sqrt(phi2corr / min(kcorr - 1, rcorr - 1)), p, ct

for c in binary_cols:
    v, p, _ = cramers_v(data[c].fillna('<MISSING>'), y)
    assoc.append([c, 'Cramers_V', len(data), v, p])
add(lines, 'UNIVARIATE ASSOCIATION WITH TARGET (DESCRIPTIVE ONLY; UNADJUSTED P VALUES)')
add(lines, pd.DataFrame(assoc, columns=[
    'predictor', 'measure', 'n_used', 'effect_size', 'p_value'
    ]).sort_values('effect_size', key=lambda s: s.abs(), ascending=False).to_string(index=False, na_rep='NA'))
add(lines, '')

corr = data[pnum].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).corr(method='spearman', min_periods=3)
pairs = []
for i, a in enumerate(corr.columns):
    for b in corr.columns[i+1:]:
        pairs.append([a, b, corr.loc[a,b]])
pairs = pd.DataFrame(pairs, columns=['predictor_1', 'predictor_2', 'spearman_rho']).dropna()
add(lines, 'NUMERIC DEPENDENCE')
add(lines, pairs.assign(abs_rho=pairs.spearman_rho.abs()).sort_values('abs_rho', ascending=False).drop(columns='abs_rho').to_string(index=False, na_rep='NA'))
add(lines, '')

add(lines, 'RAW-TO-PROCESSED AUDIT')
add(lines, f'Equal raw/processed row count: {len(raw_data) == len(data)}')
add(lines, 'Raw columns not present verbatim in processed data:')
add(lines, ', '.join([c for c in raw_data.columns if c not in data.columns]))
add(lines, 'Processed columns not present verbatim in raw data:')
add(lines, ', '.join([c for c in data.columns if c not in raw_data.columns]))
add(lines, '')
add(lines, 'REPORTING NOTES')
add(lines, 'Treat missing arm features as structural until the assay design confirms otherwise; do not call them MCAR or impute them by default.')
with open('../data/data_characterization.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
