from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('diabetes_prediction.joblib')

@app.route('/')

def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])

def predict():
    input_values = request.form.values()

    float_values = []
    for value in input_values:
        float_values.append(float(value))

    features = np.array([float_values])

    prediction = model.predict(features)

    if prediction[0] == 1:
        output = "So sorry, Yoy have diabetes."
    else:
        output = "You dont have diabetes, stay healthy."

    return render_template('home.html', prediction_result=output)

if __name__ == "__main__":
    app.run(debug=True)