
import joblib
import pandas as pd


# Load the trained machine learning model
model = joblib.load("models/best_churn_model.pkl")


def predict_churn(customer_data):

    # Convert customer information into a DataFrame
    customer_df = pd.DataFrame([customer_data])

    # Predict churn
    prediction = model.predict(customer_df)[0]

    # Get probability of churn
    probabilities = model.predict_proba(customer_df)[0]

    churn_probability = probabilities[1]

    # Display prediction result
    if prediction == 1:
        result = "Customer is likely to leave"
    else:
        result = "Customer is likely to stay"

    return {
        "prediction": result,
        "churn_probability": round(float(churn_probability) * 100, 2)
    }


# Example customer information
if __name__ == "__main__":

    customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 140.0
    }

    result = predict_churn(customer)

    print("\nCustomer Churn Prediction")
    print("-------------------------")
    print("Prediction:", result["prediction"])
    print("Churn Probability:", str(result["churn_probability"]) + "%")
