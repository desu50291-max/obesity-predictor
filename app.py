import json
import joblib
import pandas as pd
import gradio as gr
import os


model = joblib.load("obesity_rf_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

with open("metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

features = metadata["features"]

def predict_obesity(
    Gender, Age, Height, Weight, family_history_with_overweight,
    FAVC, FCVC, NCP, CAEC, SMOKE, CH2O, SCC, FAF, TUE, CALC, MTRANS
):
    row = {
        "Gender": Gender,
        "Age": float(Age),
        "Height": float(Height),
        "Weight": float(Weight),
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
    df = pd.DataFrame([{k: row[k] for k in features if k in row}])
    pred_idx = int(model.predict(df)[0])
    pred_label = label_encoder.inverse_transform([pred_idx])[0]

    probs = model.predict_proba(df)[0]
    prob_dict = {
        label_encoder.inverse_transform([i])[0]: float(p)
        for i, p in enumerate(probs)
    }
    return pred_label, prob_dict

inputs = [
    gr.Dropdown(["Male", "Female"], label="Gender", value="Male"),
    gr.Number(label="Age", value=23),
    gr.Number(label="Height (m)", value=1.72),
    gr.Number(label="Weight (kg)", value=75),
    gr.Dropdown(["yes", "no"], label="Family History with Overweight", value="yes"),
    gr.Dropdown(["yes", "no"], label="Frequent High-Calorie Food (FAVC)", value="yes"),
    gr.Slider(1, 3, step=0.1, label="Vegetable Consumption (FCVC)", value=2.0),
    gr.Slider(1, 4, step=0.1, label="Number of Main Meals (NCP)", value=3.0),
    gr.Dropdown(["no", "Sometimes", "Frequently", "Always"], label="Food Between Meals (CAEC)", value="Sometimes"),
    gr.Dropdown(["yes", "no"], label="Smoke (SMOKE)", value="no"),
    gr.Slider(1, 3, step=0.1, label="Daily Water Intake (CH2O)", value=2.0),
    gr.Dropdown(["yes", "no"], label="Monitor Calories (SCC)", value="no"),
    gr.Slider(0, 3, step=0.1, label="Physical Activity Frequency (FAF)", value=1.0),
    gr.Slider(0, 2, step=0.1, label="Time Using Tech Devices (TUE)", value=1.0),
    gr.Dropdown(["no", "Sometimes", "Frequently", "Always"], label="Alcohol Consumption (CALC)", value="Sometimes"),
    gr.Dropdown(
        ["Automobile", "Motorbike", "Bike", "Public_Transportation", "Walking"],
        label="Transportation (MTRANS)",
        value="Public_Transportation"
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
    description="Enter lifestyle and physical details to predict the obesity class."
)

if __name__ == "__main__":
    
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
