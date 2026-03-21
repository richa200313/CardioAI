from flask import Flask, request, jsonify
from flask_cors import CORS
import inference

app = Flask(__name__)
CORS(app)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        # Expected keys from frontend to match the 16 features exactly
        patient_data = {
            'age': float(data.get('age', 45)),
            'sex': int(data.get('sex', 1)),
            'occupation': int(data.get('occupation', 1)),
            'systolic_bp': float(data.get('systolic_bp', 120)),
            'diastolic_bp': float(data.get('diastolic_bp', 80)),
            'heart_rate': float(data.get('heart_rate', 72)),
            'diabetic': int(data.get('diabetic', 0)),
            'hypertension': int(data.get('hypertension', 0)),
            'family_history': int(data.get('family_history', 0)),
            'blood_sugar': float(data.get('blood_sugar', 90)),
            'total_cholesterol': float(data.get('total_cholesterol', 180)),
            'physical_activity': int(data.get('physical_activity', 1)),
            'smoking': int(data.get('smoking', 0)),
            'alcohol': int(data.get('alcohol', 0)),
            'diet_type': int(data.get('diet_type', 0)),
            'stress_level': int(data.get('stress_level', 5))
        }

        prediction, probabilities = inference.predict_risk(patient_data)
        risk_percentage = float(probabilities[1]) * 100
        
        return jsonify({
            'prediction': int(prediction),
            'risk_percentage': risk_percentage
        })
    except Exception as e:
        print("Error:", e)
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Running on port 5000
    app.run(port=5000, debug=True)
