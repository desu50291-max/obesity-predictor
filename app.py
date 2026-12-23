import json
import os
import joblib
import numpy as np
import pandas as pd
import gradio as gr

model = joblib.load("obesity_rf_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

with open("metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

features = metadata["features"]


def _decode_class(val):
    if isinstance(val, (int, np.integer)):
        idx = int(val)
        if label_encoder is not None and hasattr(label_encoder, "classes_"):
            if 0 <= idx < len(label_encoder.classes_):
                return str(label_encoder.inverse_transform([idx])[0])
        return str(idx)
    return str(val)


def predict_obesity(
    Gender, Age, Height, Weight, family_history_with_overweight,
    FAVC, FCVC, NCP, CAEC, SMOKE, CH2O, SCC, FAF, TUE, CALC, MTRANS
):
    try:
        age_val = float(Age)
        height_val = float(Height)
        weight_val = float(Weight)
        bmi_val = weight_val / (height_val ** 2) if height_val > 0 else 0.0

        row = {
            "id": 0,
            "Gender": Gender,
            "Age": age_val,
            "Height": height_val,
            "Weight": weight_val,
            "BMI": bmi_val,
            "family_history_with_overweight": family_history_with_overweight,
            "FAVC": FAVC,
            "FCVC": float(FCVC),
            "NCP": float(NCP),
            "CAEC": CAEC,
            "SMOKE": SMOKE,
            "CH2O": float(CH2O),
            "SCC": SCC,
            "FAF": float(FAF),
            "TUE": float(TUE),
            "CALC": CALC,
            "MTRANS": MTRANS,
        }

        ordered_row = {col: row[col] for col in features if col in row}
        df = pd.DataFrame([ordered_row])

        raw_pred = model.predict(df)[0]
        pred_label = _decode_class(raw_pred)

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df)[0]
            classes = getattr(model, "classes_", None)
            if classes is not None and len(classes) == len(probs):
                prob_dict = {_decode_class(c): float(p) for c, p in zip(classes, probs)}
            else:
                prob_dict = {_decode_class(i): float(p) for i, p in enumerate(probs)}
        else:
            prob_dict = {pred_label: 1.0}

        return pred_label, prob_dict

    except Exception as e:
        return f"{type(e).__name__}: {e}", {}


inputs = [
    gr.Dropdown(["Male", "Female"], label="Gender", value="Male"),
    gr.Number(label="Age", value=23),
    gr.Number(label="Height (m)", value=1.72),
    gr.Number(label="Weight (kg)", value=75),
    gr.Dropdown(["yes", "no"], label="Family History with Overweight", value="yes"),
    gr.Dropdown(["yes", "no"], label="Frequent High Caloric Food (FAVC)", value="yes"),
    gr.Slider(1, 3, step=0.1, label="Vegetable Consumption Frequency (FCVC)", value=2.0),
    gr.Slider(1, 4, step=0.1, label="Number of Main Meals (NCP)", value=3.0),
    gr.Dropdown(["no", "Sometimes", "Frequently", "Always"], label="Food Between Meals (CAEC)", value="Sometimes"),
    gr.Dropdown(["yes", "no"], label="Smoke (SMOKE)", value="no"),
    gr.Slider(1, 3, step=0.1, label="Daily Water Intake (CH2O)", value=2.0),
    gr.Dropdown(["yes", "no"], label="Calories Monitoring (SCC)", value="no"),
    gr.Slider(0, 3, step=0.1, label="Physical Activity Frequency (FAF)", value=1.0),
    gr.Slider(0, 2, step=0.1, label="Time Using Tech Devices (TUE)", value=1.0),
    gr.Dropdown(["no", "Sometimes", "Frequently", "Always"], label="Alcohol Consumption (CALC)", value="Sometimes"),
    gr.Dropdown(
        ["Automobile", "Motorbike", "Bike", "Public_Transportation", "Walking"],
        label="Transportation (MTRANS)",
        value="Public_Transportation",
    ),
]

demo = gr.Interface(
    fn=predict_obesity,
    inputs=inputs,
    outputs=[
        gr.Textbox(label="Predicted Obesity Level"),
        gr.Label(num_top_classes=7, label="Class Probabilities"),
    ],
    title="Obesity Level Predictor",
    description="Enter lifestyle and physical details to predict the obesity class.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
