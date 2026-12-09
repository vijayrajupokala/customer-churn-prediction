
import pandas as pd


def load_and_prepare_data(file_path="data/customer_churn.csv"):

    # Load the dataset
    df = pd.read_csv(file_path)

    # Convert TotalCharges into numeric values
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Remove customerID because it is not useful for prediction
    df = df.drop(columns=["customerID"])

    # Separate target column
    y = df["Churn"].map({"Yes": 1, "No": 0})

    # Separate input features
    X = df.drop(columns=["Churn"])

    # Identify numerical columns
    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # Identify categorical columns
    categorical_features = X.select_dtypes(
        include=["object", "bool"]
    ).columns.tolist()

    return X, y, numeric_features, categorical_features
