## Web Application

The project includes a web interface built using HTML, CSS, JavaScript, and FastAPI.

Users can enter customer information and receive churn predictions with probability scores.

![Customer Churn Prediction Web Application](screenshots/web_app.png)

## Model Performance

Three machine learning algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

### Evaluation Metrics

| Model               | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |   80.55% |    65.72% | 55.88% |   60.40% |  84.19% |
| Decision Tree       |   72.89% |    48.96% | 50.53% |   49.74% |  65.73% |
| Random Forest       |   77.79% |    60.34% | 47.59% |   53.21% |  81.62% |

**Best Performing Model:** Logistic Regression

### Model Evaluation Visualizations

#### Accuracy Comparison

![Accuracy Comparison](results/accuracy_comparison.png)

#### Metrics Comparison

![Metrics Comparison](results/metrics_comparison.png)

#### Confusion Matrices

**Logistic Regression**
![Logistic Regression Confusion Matrix](results/confusion_matrix_logistic_regression.png)

**Decision Tree**
![Decision Tree Confusion Matrix](results/confusion_matrix_decision_tree.png)

**Random Forest**
![Random Forest Confusion Matrix](results/confusion_matrix_random_forest.png)

#### ROC Curve

![ROC Curve](results/roc_curve.png)

#### Precision-Recall Curve

![Precision Recall Curve](results/precision_recall_curve.png)

### Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- FastAPI
- HTML, CSS and JavaScript
- Git and GitHub
