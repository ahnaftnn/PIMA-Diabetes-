import gradio as gr
import joblib
import json
import numpy as np
import pandas as pd

model = joblib.load('best_diabetes_model.pkl')
with open('feature_columns.json') as f:
    feature_cols = json.load(f)

def predict_diabetes(
    Pregnancies, Glucose, BloodPressure, SkinThickness,
    Insulin, BMI, DiabetesPedigreeFunction, Age
):
    Glucose       = np.clip(Glucose, 44, 199)
    BloodPressure = np.clip(BloodPressure, 24, 122)
    SkinThickness = np.clip(SkinThickness, 7, 63)
    Insulin       = np.clip(Insulin, 14, 318)
    BMI           = np.clip(BMI, 18.2, 52.3)

    

    row = pd.DataFrame([[
        Pregnancies, Glucose, BloodPressure, SkinThickness,
        Insulin, BMI, DiabetesPedigreeFunction, Age,
        
    ]], columns=feature_cols)

    prob  = model.predict_proba(row)[0, 1]
    label = "Diabetic 🔴" if prob >= 0.5 else "Not Diabetic 🟢"
    return label, f"{prob:.2%}"

demo = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Slider(0, 17, step=1,   value=3,    label="Pregnancies"),
        gr.Slider(44, 199, step=1, value=120,  label="Glucose (mg/dL)"),
        gr.Slider(24, 122, step=1, value=72,   label="Blood Pressure (mm Hg)"),
        gr.Slider(7, 63,   step=1, value=29,   label="Skin Thickness (mm)"),
        gr.Slider(14, 846, step=1, value=80,   label="Insulin (μU/mL)"),
        gr.Slider(18.2, 67.1, step=0.1, value=32.0, label="BMI (kg/m²)"),
        gr.Slider(0.08, 2.42, step=0.01, value=0.47, label="Diabetes Pedigree Function"),
        gr.Slider(21, 81, step=1, value=33,    label="Age (years)"),
    ],
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Probability of Diabetes"),
    ],
    title="🩺 Diabetes Risk Predictor",
    description="Trained on the Pima Indians Diabetes Dataset using a tuned Random Forest.",
    examples=[
        [6, 148, 72, 35, 0,  33.6, 0.627, 50],
        [1, 85,  66, 29, 0,  26.6, 0.351, 31],
    ],
    theme=gr.themes.Soft()
)

demo.launch()