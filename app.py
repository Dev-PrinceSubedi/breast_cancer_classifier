from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)
model = pickle.load(open('breast_cancer.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Collect input from form
    features = [
        float(request.form['mean_radius']),
        float(request.form['mean_texture']),
        float(request.form['mean_perimeter']),
        float(request.form['mean_area']),
        float(request.form['mean_smoothness']),
        float(request.form['mean_compactness']),
        float(request.form['mean_concavity']),
        float(request.form['mean_concave_points']),
        float(request.form['mean_symmetry']),
        float(request.form['mean_fractal_dimension']),
        float(request.form['radius_error']),
        float(request.form['texture_error']),
        float(request.form['perimeter_error']),
        float(request.form['area_error']),
        float(request.form['smoothness_error']),
        float(request.form['compactness_error']),
        float(request.form['concavity_error']),
        float(request.form['concave_points_error']),
        float(request.form['symmetry_error']),
        float(request.form['fractal_dimension_error']),
        float(request.form['worst_radius']),
        float(request.form['worst_texture'])
    ]

    # Convert to numpy array and predict
    input_data = np.array([features])
    prediction = model.predict(input_data)[0]

    result = "Malignant (Cancer Detected)" if prediction == 1 else "Benign (No Cancer Detected)"
    return render_template('index.html', prediction_text=f'Result: {result}')

if __name__ == '__main__':
    app.run(debug=True)
