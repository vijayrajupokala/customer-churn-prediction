# Customer Churn Prediction Using Machine Learning

## Project Overview

Customer Churn Prediction is a machine learning project that predicts whether a customer is likely to leave a telecommunications company.

The project uses customer information such as tenure, contract type, monthly charges, and internet services to predict churn.

It also provides a REST API using FastAPI to generate predictions for new customers.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression
- Decision Tree
- Random Forest
- FastAPI
- Uvicorn
- Joblib

## Machine Learning Models

Three classification algorithms were trained and evaluated:

| Model               | Accuracy | F1 Score |
| ------------------- | -------: | -------: |
| Logistic Regression |   80.55% |   60.40% |
| Decision Tree       |   72.89% |   49.74% |
| Random Forest       |   77.79% |   53.21% |

Logistic Regression achieved the highest F1 score among the three models.

## Project Structure

customer_churn_prediction/
|
|-- app/
| |-- main.py
|
|-- data/
| |-- customer_churn.csv
|
|-- models/
| |-- best_churn_model.pkl
|
|-- src/
| |-- data_preprocessing.py
| |-- train_model.py
| |-- predict.py
|
|-- requirements.txt
|-- README.md
|-- .gitignore

## Installation and Setup

### 1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### 2. Navigate to the project folder

cd customer_churn_prediction

### 3. Create a virtual environment

python -m venv venv

### 4. Activate the environment

Windows:

venv\Scripts\activate

### 5. Install dependencies

pip install -r requirements.txt

### 6. Download the dataset

Download the IBM Telco Customer Churn dataset from:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Place the CSV file inside the data folder and name it:

customer_churn.csv

### 7. Train the machine learning models

python -m src.train_model

### 8. Start the FastAPI server

python -m uvicorn app.main:app --reload

### 9. Open API documentation

http://127.0.0.1:8000/docs

## API Endpoint

POST /predict

Accepts customer information in JSON format and returns:

- Customer churn prediction
- Churn probability

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score

## Future Improvements

- Improve model performance through hyperparameter tuning.
- Build a web-based user interface.
- Add customer churn visualizations.
- Deploy the API to a cloud platform.

## API Testing

The FastAPI application provides a REST API endpoint for customer churn prediction.

### Swagger API Documentation

![API Prediction Screenshot](screenshots/api_prediction.png)

## Author

Vijay Raju Pokala

B.Tech - Information Technology
