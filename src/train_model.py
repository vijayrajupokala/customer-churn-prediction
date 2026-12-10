
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

from src.data_preprocessing import load_and_prepare_data


# --------------------------------------------------
# 1. CREATE OUTPUT FOLDERS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading customer churn dataset...")

X, y, numeric_features, categorical_features = (
    load_and_prepare_data()
)

print("Dataset loaded successfully!")
print("Features:", X.shape)
print("Target:", y.shape)


# --------------------------------------------------
# 3. SPLIT DATASET
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 4. PREPROCESS NUMERICAL FEATURES
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# --------------------------------------------------
# 5. PREPROCESS CATEGORICAL FEATURES
# --------------------------------------------------

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# --------------------------------------------------
# 6. COMBINE PREPROCESSING
# --------------------------------------------------

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# --------------------------------------------------
# 7. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# --------------------------------------------------
# 8. INITIALIZE RESULT STORAGE
# --------------------------------------------------

results = []

best_model = None
best_model_name = None
best_f1 = -1

roc_data = {}
pr_data = {}


# --------------------------------------------------
# 9. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)
    print("=" * 50)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict customer churn
    predictions = pipeline.predict(X_test)

    # Get churn probabilities
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, probabilities)

    avg_precision = average_precision_score(
        y_test, probabilities
    )

    # Print metrics
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(roc_auc, 4))
    print("Average Precision:", round(avg_precision, 4))

    # Save metrics
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "Average Precision": avg_precision
    })

    # Store ROC curve data
    fpr, tpr, _ = roc_curve(y_test, probabilities)

    roc_data[name] = {
        "fpr": fpr,
        "tpr": tpr,
        "auc": roc_auc
    }

    # Store Precision-Recall curve data
    pr_precision, pr_recall, _ = (
        precision_recall_curve(y_test, probabilities)
    )

    pr_data[name] = {
        "precision": pr_precision,
        "recall": pr_recall,
        "ap": avg_precision
    }

    # --------------------------------------------------
    # 10. CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stay", "Leave"],
        yticklabels=["Stay", "Leave"]
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"results/confusion_matrix_{filename}.png",
        dpi=300
    )

    plt.close()

    # Print classification report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Stay", "Leave"],
            zero_division=0
        )
    )

    # Select best model based on F1 score
    if f1 > best_f1:

        best_f1 = f1
        best_model = pipeline
        best_model_name = name


# --------------------------------------------------
# 11. SAVE MODEL EVALUATION RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/model_evaluation.csv",
    index=False
)

print("\nModel Evaluation Results:")
print(results_df.round(4).to_string(index=False))


# --------------------------------------------------
# 12. ACCURACY COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(9, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Accuracy Comparison of Machine Learning Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "results/accuracy_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. PRECISION, RECALL AND F1 COMPARISON
# --------------------------------------------------

metrics_df = results_df.melt(
    id_vars="Model",
    value_vars=["Precision", "Recall", "F1 Score"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=metrics_df,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Precision, Recall and F1 Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.ylim(0, 1)

plt.xticks(rotation=15)
plt.legend(title="Evaluation Metric")

plt.tight_layout()

plt.savefig(
    "results/metrics_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. ROC CURVE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(8, 6))

for name, data in roc_data.items():

    plt.plot(
        data["fpr"],
        data["tpr"],
        label=f"{name} (AUC = {data['auc']:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/roc_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 15. PRECISION-RECALL CURVE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(8, 6))

for name, data in pr_data.items():

    plt.plot(
        data["recall"],
        data["precision"],
        label=f"{name} (AP = {data['ap']:.3f})"
    )

plt.title("Precision-Recall Curve Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/precision_recall_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 16. SAVE BEST MODEL
# --------------------------------------------------

joblib.dump(
    best_model,
    "models/best_churn_model.pkl"
)


# --------------------------------------------------
# 17. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETED")
print("=" * 50)

print("Best Model:", best_model_name)
print("Best F1 Score:", round(best_f1, 4))

print("\nModel saved at:")
print("models/best_churn_model.pkl")

print("\nEvaluation results saved at:")
print("results/model_evaluation.csv")

print("\nAll graphs saved inside:")
print("results/")

print("\nProject evaluation completed successfully!")
# Display all generated graphs
plt.show()