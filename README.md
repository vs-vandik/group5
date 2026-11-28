# Group 5 — TalentGuard

TalentGuard is a Shiny for Python web app for exploring employee attrition patterns in a fictional HR dataset.

## Run locally

From the repository root, using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r TalentGuard/requirements.txt
.\.venv\Scripts\python.exe -m shiny run --reload --launch-browser TalentGuard/app.py
```

For setup details, the app pages, model notes, and limitations, see [TalentGuard/README.md](TalentGuard/README.md).
