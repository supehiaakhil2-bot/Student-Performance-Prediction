# Student Performance Prediction Website

Flask web app built from the supplied `student_performance.csv` dataset.

## Run locally (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py train_model.py
py app.py
```

Open http://127.0.0.1:5000

## Render deployment

Build command: `pip install -r requirements.txt && python train_model.py`
Start command: `gunicorn app:app`

Choose the Free web service instance if available in your Render account. Free instances may sleep when idle.
