from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "student_model.pkl"
app = Flask(__name__)
model = joblib.load(MODEL_PATH)

# Field metadata is based on the supplied student_performance.csv dataset.
choices = {
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["U", "R"],
    "famsize": ["GT3", "LE3"], "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["course", "home", "reputation", "other"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["yes", "no"], "famsup": ["yes", "no"],
    "paid": ["yes", "no"], "activities": ["yes", "no"],
    "nursery": ["yes", "no"], "higher": ["yes", "no"],
    "internet": ["yes", "no"], "romantic": ["yes", "no"]
}
numeric_fields = [
    ("age", "Age", 15, 22), ("Medu", "Mother's education (0–4)", 0, 4),
    ("Fedu", "Father's education (0–4)", 0, 4),
    ("traveltime", "Travel time (1–4)", 1, 4),
    ("studytime", "Weekly study time (1–4)", 1, 4),
    ("failures", "Past class failures (0–4)", 0, 4),
    ("famrel", "Family relationship (1–5)", 1, 5),
    ("freetime", "Free time (1–5)", 1, 5),
    ("goout", "Going out (1–5)", 1, 5),
    ("Dalc", "Workday alcohol consumption (1–5)", 1, 5),
    ("Walc", "Weekend alcohol consumption (1–5)", 1, 5),
    ("health", "Health (1–5)", 1, 5), ("absences", "School absences", 0, 100),
    ("G1", "First period grade (0–20)", 0, 20),
    ("G2", "Second period grade (0–20)", 0, 20)
]
categorical_labels = {
    "school":"School", "sex":"Sex", "address":"Home address type",
    "famsize":"Family size", "Pstatus":"Parent cohabitation status",
    "Mjob":"Mother's job", "Fjob":"Father's job", "reason":"Reason for choosing school",
    "guardian":"Guardian", "schoolsup":"Extra educational support",
    "famsup":"Family educational support", "paid":"Extra paid classes",
    "activities":"Extra-curricular activities", "nursery":"Attended nursery",
    "higher":"Wants higher education", "internet":"Internet access",
    "romantic":"In a romantic relationship"
}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    if request.method == "POST":
        try:
            row = {}
            for field, options in choices.items():
                value = request.form.get(field, "")
                if value not in options:
                    raise ValueError("Please select valid values for all dropdown fields.")
                row[field] = value
            for field, label, minimum, maximum in numeric_fields:
                value = int(request.form.get(field, ""))
                if not minimum <= value <= maximum:
                    raise ValueError(f"{label} must be between {minimum} and {maximum}.")
                row[field] = value
            feature_order = [
                "school","sex","age","address","famsize","Pstatus","Medu","Fedu",
                "Mjob","Fjob","reason","guardian","traveltime","studytime","failures",
                "schoolsup","famsup","paid","activities","nursery","higher","internet",
                "romantic","famrel","freetime","goout","Dalc","Walc","health",
                "absences","G1","G2"
            ]
            data = pd.DataFrame([[row[c] for c in feature_order]], columns=feature_order)
            prediction = round(float(model.predict(data)[0]), 2)
            prediction = max(0, min(20, prediction))
        except Exception as exc:
            error = str(exc) if isinstance(exc, ValueError) else "Please enter all fields correctly."
    return render_template("index.html", choices=choices, numeric_fields=numeric_fields,
                           categorical_labels=categorical_labels, prediction=prediction, error=error)

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
