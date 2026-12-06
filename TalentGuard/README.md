# TalentGuard

TalentGuard is a **Shiny for Python** web app for exploring employee attrition patterns and illustrating an attrition risk model. It uses the fictional IBM HR Analytics dataset; it is a demonstration, not a tool for decisions about real employees.

## Run locally

Run these commands from the repository root (`group5`). Python 3.10 or newer is required.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r TalentGuard/requirements.txt
.\.venv\Scripts\python.exe -m shiny run --reload --launch-browser TalentGuard/app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r TalentGuard/requirements.txt
.venv/bin/python -m shiny run --reload --launch-browser TalentGuard/app.py
```

The app is served locally by Shiny. Stop it with `Ctrl+C`. To run without automatically opening a browser, omit `--launch-browser`.

If you already have a virtual environment, activate it and install the requirements with:

```bash
python -m pip install -r TalentGuard/requirements.txt
python -m shiny run --reload --launch-browser TalentGuard/app.py
```

## Pages

| Page | What it does |
|---|---|
| **Home** | Summarizes the sample data and links to the other pages. |
| **Workforce Overview** | Includes two tabs with shared filters. **Overview** shows KPIs, attrition breakdowns and profile bubbles. **Workforce Insights** compares leavers and stayers, explores combinations of workforce groups, and provides a downloadable sample risk list. |
| **Investigate** | Estimates attrition risk, explains model drivers and shows the assigned employee profile and possible retention measures. |
| **Model Performance** | Shows held-out metrics and charts, compares candidate models, lets you explore thresholds, and can retrain the model. |

## Project structure

```text
group5/
├── TalentGuard/
│   ├── app.py                  # Shiny app entry point and top-level navigation
│   ├── pages/                  # Shiny modules for the five pages and shared UI
│   ├── src/                    # Data preparation, model, prediction, and charts
│   ├── data/                   # Cleaned fictional IBM HR sample
│   ├── models/                 # Saved model bundle
│   ├── www/                    # Static CSS and favicon served by Shiny
│   └── requirements.txt        # Python dependencies
└── .venv/                      # Local virtual environment (created by setup steps)
```

## Model and data

The app uses the fictional IBM HR Analytics Employee Attrition sample: 1,470 records, including 237 recorded leavers. The cleaned CSV is `TalentGuard/data/employee_attrition.csv`. Constant columns and the employee identifier are removed; an age group band is added.

The training script compares logistic regression, random forest, and gradient boosting using 5-fold cross-validation on a training split. It selects an alert threshold using out-of-fold predictions, evaluates the selected model on a held-out test split, and saves the bundle to `TalentGuard/models/attrition_model.joblib`.

Employee profiles use a separate, fitted four-cluster model. The app reads its original preprocessing parameters, weights and centroids from `TalentGuard/models/talentguard_clustering.json` and assigns the nearest centroid. Profile membership is distinct from the attrition probability. A synthetic point exactly between two centroids can receive a different ID in the portable calculation because of floating-point rounding. When the computed distances tie, the portable calculation selects the lowest cluster ID.

To run the clustering regression tests, use `python -m unittest discover -s tests` from the `TalentGuard` directory in the app environment.

To retrain, run the command from the `TalentGuard` directory so Python can resolve the `src` package.

```bash
# macOS or Linux, from the repository root
cd TalentGuard
../.venv/bin/python -m src.train_model
```

```powershell
# Windows PowerShell, from the repository root
Set-Location TalentGuard
..\.venv\Scripts\python.exe -m src.train_model
```

The native Python app attempts to train and save a replacement if the saved model is missing or cannot be loaded. The browser app shows a startup error instead and keeps the original model read-only.

## Deployment

The [Shinylive build guide](../deployment/BUILD.txt) gives the GitHub Pages export and preview commands. The browser build uses its own pinned dependencies and the checked-in Pyodide runtime. Native Shiny uses the dependencies in `requirements.txt`.

## Limitations and responsible use

- The dataset is fictional and small, so its patterns illustrate the app rather than describe a real workforce.
- The model captures associations, not causes. Its feature comparisons are what-if changes to one input at a time, not causal explanations.
- The “Employees to watch” page scores records from this historical dataset; it is an interface demonstration, not a future forecast.
- Attributes including age, gender, and marital status are present in the analysis/model. Do not use these sample predictions for hiring, firing, promotion, pay, or other decisions about people.
