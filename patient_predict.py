
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("best_cardio_model.joblib")

# Enter patient details
patient = {
    "age": 50,
    "gender": 2,
    "height": 170,
    "weight": 68,
    "ap_hi": 120,
    "ap_lo": 80,
    "cholesterol": 0,
    "gluc": 0,
    "smoke": 0,
    "alco": 0,
    "active": 1
}

# Convert patient data into DataFrame
patient_df = pd.DataFrame([patient])

# Get prediction
prediction = model.predict(patient_df)[0]

# Get probability
probabilities = model.predict_proba(patient_df)[0]

# Find probability for class 1
class_one_index = list(model.classes_).index(1)

risk = probabilities[class_one_index] * 100

# Display result
print("\nCARDIOVASCULAR DISEASE PREDICTION")
print("--------------------------------")

if prediction == 1:
    print("Prediction: Cardiovascular Disease Detected")
else:
    print("Prediction: No Cardiovascular Disease Detected")

print(f"Estimated model probability: {risk:.2f}%")
