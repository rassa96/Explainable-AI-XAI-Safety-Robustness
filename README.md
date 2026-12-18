# SafeLoan AI

A complete Streamlit project for **Home Credit Default Risk** that combines:

- **Explainability:** local SHAP contributions for every assessment.
- **Robustness:** ±5% numeric perturbation testing and stability metrics.
- **Safety:** impossible-input validation, a 45%–55% human-review band, and a gender fairness audit.
- **Responsible use:** gender is audit-only and is never supplied to the classifier.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Use **Train / retrain model** in the sidebar. If no Kaggle dataset is available, the app generates and clearly labels a synthetic demo dataset.

## Accounts

Register a username, a 6–8 character password, and a 6-digit reset PIN to access the assessment and
audit screens. If the password is forgotten, use **Forgot password?** and provide the username and
PIN to set a new password. Passwords and PINs are stored as salted scrypt hashes in the local SQLite
database at `data\users.sqlite3`. Five incorrect reset PIN attempts lock password resets for 15 minutes.
Existing accounts created before PIN support can log in with their current password, then set a new
6–8 character password and reset PIN to finish updating the account.

This is a learning prototype, not production authentication. Passwords limited to 6–8 characters and
user-chosen PINs are not suitable for real accounts, and login attempts are not rate-limited. Use a
managed identity provider before public deployment.

## Use Home Credit data

1. Download the Home Credit Default Risk `application_train.csv` from Kaggle.
2. Put it at `data\application_train.csv`.
3. Train from the UI, or run:

```powershell
python -m loan_ai.training --data data\application_train.csv
```

The loader requires the following Home Credit fields:

`TARGET`, `CODE_GENDER`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`,
`DAYS_BIRTH`, `DAYS_EMPLOYED`, `EXT_SOURCE_1..3`, `NAME_EDUCATION_TYPE`,
`NAME_FAMILY_STATUS`, and `NAME_HOUSING_TYPE`.

## Project structure

- `loan_ai\data.py` — Kaggle loader and clearly labelled demo generation.
- `loan_ai\model.py` — imputation, encoding, noise-augmented Random Forest training, evaluation, and persistence.
- `loan_ai\explain.py` — local SHAP explanations.
- `loan_ai\safety.py` — validation, human-review policy, perturbation tests, and fairness reporting.
- `loan_ai\training.py` — command-line training entry point.
- `loan_ai\auth.py` — local SQLite account registration, password verification, and PIN-based resets.
- `streamlit_app.py` — interactive assessment and audit UI.

## Evaluation policy

The target `1` represents default. A probability above 50% becomes `REJECT`; below 50% becomes
`APPROVE`; and values from 45% through 55% become `HUMAN REVIEW`. The human-review rule deliberately
overrides the binary threshold.

The fairness table reports selection rate, true-positive rate, and observed target rate by
`CODE_GENDER`. These diagnostics do not establish legal compliance or causal fairness. Use them with
domain experts, affected stakeholders, periodic monitoring, and jurisdiction-specific credit rules.

## Tests

```powershell
pytest
```

## Limitations

This repository is an educational prototype, not a production lending system. Before deployment, add
calibration, drift monitoring, formal fairness constraints, protected-feature governance, appeal
processes, audit logging, secure model serving, and an independent compliance review.
