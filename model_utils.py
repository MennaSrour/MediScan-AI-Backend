import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
le = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))
severity_map = joblib.load(os.path.join(BASE_DIR, "severity_map.pkl"))
columns = joblib.load(os.path.join(BASE_DIR, "symptom_columns.pkl"))


def build_input(symptoms):
    row = dict.fromkeys(columns, 0)

    for s in symptoms:
        if s in severity_map:
            # نحط العرض في أول خانة فاضية
            for col in columns:
                if row[col] == 0:
                    row[col] = severity_map[s]
                    break

    return pd.DataFrame([row])


def predict_disease(symptoms):
    df_input = build_input(symptoms)
    pred = model.predict(df_input)[0]
    return le.inverse_transform([pred])[0]


def predict_disease_proba(symptoms):
    df_input = build_input(symptoms)
    probs = model.predict_proba(df_input)[0]

    diseases = le.inverse_transform(model.classes_)
    results = sorted(
        zip(diseases, probs),
        key=lambda x: x[1],
        reverse=True
    )
    return results


def calculate_risk(symptoms):
    return sum(severity_map.get(s, 0) for s in symptoms)


def risk_level(score):
    if score >= 15:
        return "High 🔴"
    elif score >= 7:
        return "Medium 🟡"
    else:
        return "Low 🟢"
    
def explain_prediction(symptoms):
    return [
        f"{s} → severity {severity_map.get(s, 0)}"
        for s in symptoms
    ]
