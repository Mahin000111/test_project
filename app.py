# gradio app

import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1. Load the model
with open("student_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# 2. Prediction function
def predict_hsc(
    gender, age, address, famsize,
    Pstatus, M_Edu, F_Edu, M_Job, F_Job,
    relationship, smoker, tuition_fee, time_friends,
    ssc_result
):

    # Create input dataframe
    input_df = pd.DataFrame(
        [[
            gender, age, address, famsize, Pstatus,
            M_Edu, F_Edu, M_Job, F_Job, relationship,
            smoker, tuition_fee, time_friends, ssc_result
        ]],
        columns=[
            'gender', 'age', 'address', 'famsize', 'Pstatus',
            'M_Edu', 'F_Edu', 'M_Job', 'F_Job', 'relationship',
            'smoker', 'tuition_fee', 'time_friends', 'ssc_result'
        ]
    )

    # Predict
    prediction = model.predict(input_df)[0]

    # Clip GPA between 0 and 5
    prediction = np.clip(prediction, 0, 5)

    return f"Predicted HSC Result (GPA): {prediction:.2f}"

# 3. Gradio interface
inputs = [
    gr.Radio(["M", "F"], label="Gender"),
    gr.Number(label="Age", value=18),
    gr.Radio(["Urban", "Rural"], label="Address"),
    gr.Radio(["GT3", "LE3"], label="Family Size"),
    gr.Radio(["Together", "Apart"], label="Parent Status"),
    gr.Slider(0, 4, step=1, label="Mother's Education"),
    gr.Slider(0, 4, step=1, label="Father's Education"),
    gr.Dropdown(["At_home", "Health", "Other", "Services", "Teacher"], label="Mother's Job"),
    gr.Dropdown(["Teacher", "Other", "Services", "Health", "Business", "Farmer"], label="Father's Job"),
    gr.Radio(["Yes", "No"], label="Relationship"),
    gr.Radio(["Yes", "No"], label="Smoker"),
    gr.Number(label="Tuition Fee"),
    gr.Slider(1, 5, step=1, label="Time with Friends"),
    gr.Number(label="SSC Result (GPA)")
]

app = gr.Interface(
    fn=predict_hsc,
    inputs=inputs,
    outputs="text",
    title="HSC Result Predictor"
)

app.launch(share=True)
