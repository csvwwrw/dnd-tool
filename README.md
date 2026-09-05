This repository contains data and code for training machine‑learning models that predict the success of DNA‑based biosensors and for using a trained model to design new sensor arm sequences for a given analyte.

The contents allow for
1. **Process replication** - data preparation, data characterization, training three classifiers, generating comparable performance reports.
2. **Tool usage (`main.py`)** – a command‑line tool that proposes high‑probability biosensor designs for a new analyte sequence using the trained Histogram Gradient Boosting Classifier (HGB) model.

## Repository structure

- `data/`
  - `raw_data.csv` – original experimental data table.
  - `data.csv` – processed feature table used for model training (created via `src/data_prep.py`).
  - `data_characterization.txt` – descriptive report on data quality and structure (created via `src/data_characterization.py`).
- `models/`
  - `*_model.joblib` – trained models (created via `src/model_training.py`).
  - `*_metrics.txt` – text reports summarizing cross‑validation and test performance for each model (also created via `src/model_training.py`).
- `src/`
  - `data_prep.py` – preprocessing and feature engineering.
  - `data_characterization.py` – data characterization and report generation.
  - `model_training.py` – classifier training, evaluation, model and report export.
  - `main.py` – biosensor‑design command‑line tool driven by the trained HGB model.

## Command‑line biosensor design tool (`main.py`)

`src/main.py` is a command‑line interface that takes an analyte DNA sequence (FASTA), optional comparison sequences and primers, and returns a ranked list of biosensor arm designs with predicted success probabilities and thermodynamic descriptors.

### Argument parsing

   - Required positional argument:
     - `analyte_fastafile` – FASTA file containing the analyte DNA sequence.

   - Sensor type (mutually exclusive, **one required**):

     - `--dnazyme_binary` / `-bidz` – binary DNAzyme sensor with 2 arms.
     - `--dnazyme_dnm` / `-dnm` – DNM DNAzyme with 3 arms.
     - `--g_quadruplex` / `-g4` – G‑quadruplex sensor with 4 arms.

   - Analyte type (mutually exclusive, **one required**):

     - `--dsDNA` / `-ds` – double‑stranded DNA analyte.
     - `--ssDNA` / `-ss` – single‑stranded DNA analyte.
     - `--amplicon` / `-ampl` – amplicon analyte.

   - Optional arguments:

     - `--window_length` / `-wl` – target sequence length in bases for the binding region (default 100; must be ≥ 72 = 18 × 4).
     - `--compare_fastafile` / `-c` – FASTA file with sequences for cross‑comparisons (to avoid arms binding multiple sites in off‑targets).
     - `--primers` / `-p` – TXT file with forward and backward primers:
       - Line 1: `F0: <primer_sequence>`
       - Line 2: `B0: <primer_sequence>`.
     - `--output` / `-o` – output directory prefix for saving the report.
  
### Example usage

Assuming you have:

- Analyte FASTA: `example_analyte.fasta`
- Comparison FASTA (off‑target sequence): `off_target.fasta`
- Primer file: `primers.txt`
- Output directory: `reports/`

Binary DNAzyme sensor for a dsDNA analyte:

```bash
cd src
python main.py \
    example_analyte.fasta \
    --dnazyme_binary \
    --dsDNA \
    --window_length 100 \
    --compare_fastafile off_target.fasta \
    --primers primers.txt \
    --output reports
```

DNM DNAzyme sensor for an amplicon analyte:

```bash
python main.py \
    example_analyte.fasta \
    --dnazyme_dnm \
    --amplicon \
    --window_length 120 \
    --primers primers.txt \
    --output reports
```

G‑quadruplex sensor for an ssDNA analyte without primers:

```bash
python main.py \
    example_analyte.fasta \
    --g_quadruplex \
    --ssDNA \
    --window_length 100 \
    --output reports
```

Each run produces a timestamped text report with the top 3 designs and their predicted success probabilities and thermodynamic summaries.

## Model training process replication

The input data resides in `data/raw_data.csv`

### Data and preprocessing

Run:

```bash
cd src
python data_prep.py
```

This generates `data/data.csv`.

### Data characterisation report

Run:

```bash
cd src
python data_characterization.py
```

This script reads both `../data/raw_data.csv` and the processed `../data/data.csv`, performs an extensive audit, and writes `../data/data_characterization.txt`.

### Model training and evaluation (process replication)

Model training script trains a classification model to predict `class_2` from the features in `../data/data.csv`, evaluates it with repeated stratified \( k \)‑fold cross‑validation, and writes a performance report and serialized model to `../models/`.

Run **after preprocessing**:

   ```bash
   cd src
   python model_training.py
   ```

Then, run twice more, changing  `MODEL_TYPE` from `hgb` to `rf` and `logreg`.

For each run (depending on `MODEL_TYPE`) following files are generated:

   - `../models/{MODEL_TYPE}_metrics.txt` – human‑readable text report combining CV summaries, test metrics, and feature importance table.
   - `../models/{MODEL_TYPE}_model.joblib` – serialized `scikit‑learn` model (or pipeline, for logistic regression).
