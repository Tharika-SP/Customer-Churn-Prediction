# Customer Churn Prediction Using Apriori Algorithm and Ensemble Learning

## 1. Project Overview

Customer churn occurs when customers discontinue the services provided by a company. Predicting customer churn helps businesses identify customers who are likely to leave and develop better customer retention strategies.

This project implements customer churn prediction using the Apriori algorithm for feature selection and multiple machine learning classification algorithms. It also uses a Hard Voting Ensemble Classifier to combine predictions from different models.

The project is based on the research paper by Azzam et al. (2023).

## 2. Project Objectives

- Analyze customer behaviour and identify churn patterns.
- Apply the Apriori algorithm for frequent pattern mining and feature selection.
- Compare machine learning models using all features and Apriori-selected features.
- Implement ensemble learning using a Hard Voting Classifier.
- Evaluate model performance using multiple evaluation metrics.

## 3. Dataset

**Dataset:** IBM Telco Customer Churn

- Total records: 7,043 customers
- Total columns: 21
- Target variable: Churn
- Training and testing split: 80:20
- Test records: 1,409

Dataset file: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## 4. Technologies Used

- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Mlxtend
- NetworkX

**Development Environment:** Google Colab / Jupyter Notebook

## 5. Project Workflow

1. Dataset Loading and Exploration
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Correlation and Mutual Information Analysis
5. Frequent Pattern Mining using Apriori
6. Association Rule Generation
7. Feature Selection
8. Machine Learning Model Training
9. Hard Voting Ensemble Implementation
10. Model Evaluation and Comparison

## 6. Algorithms Implemented

### Apriori Algorithm

Used for frequent itemset mining and association rule generation.

- Minimum support: 0.70
- Lift threshold: 1
- Selected features: 6 out of 19 original features

Selected features:
- SeniorCitizen
- Dependents
- tenure
- PhoneService
- MonthlyCharges
- TotalCharges

### Machine Learning Classification Algorithms

The following six classification algorithms are implemented:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Gaussian Naive Bayes
5. Decision Tree
6. Random Forest

### Ensemble Learning

A Hard Voting Ensemble Classifier combines the predictions of all six classification models to produce the final prediction.

## 7. Results and Performance

The models were evaluated using all 19 features and the 6 Apriori-selected features.

### Accuracy Comparison

| Algorithm | All Features | Apriori Features |
|---|---:|---:|
| Logistic Regression | 79.84% | 79.06% |
| KNN | 74.24% | 78.07% |
| SVM | 79.35% | 79.21% |
| Naive Bayes | 74.52% | 76.15% |
| Decision Tree | 72.89% | 72.46% |
| Random Forest | 79.49% | 76.79% |
| Voting Ensemble | 79.06% | 79.49% |

### Key Findings

- Apriori reduced the feature set from 19 to 6 features.
- The Voting Ensemble achieved 79.49% accuracy using Apriori-selected features.
- The ensemble accuracy improved by 0.43 percentage points after feature selection.
- Logistic Regression achieved the highest individual model accuracy of 79.84% using all features.
- Apriori feature selection did not improve the performance of every model.

### Evaluation Metrics

The project evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

**Important observation:** Although the Voting Ensemble achieved 79.49% accuracy, its recall for identifying churned customers was 43%. This highlights the importance of evaluating recall and F1-score alongside accuracy.

## 8. Project Structure

```text
Customer-Churn-Prediction/
│
├── Customer_Churn_Apriori_Ensemble (1).ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── README.md
└── requirements.txt
```

## 9. How to Run the Project

1. Clone or download this repository.
2. Install the required Python libraries.
3. Open the Jupyter Notebook using Google Colab or Jupyter Notebook.
4. Upload the dataset CSV file if required.
5. Run all notebook cells to execute the project.

## 10. Future Enhancements

- Improve churn detection using class imbalance handling techniques.
- Explore feature selection using mutual information and model-based importance.
- Experiment with Soft Voting and Stacking classifiers.
- Apply cross-validation and hyperparameter tuning.
- Improve churn recall through threshold optimization.

## 11. References

Azzam, D., Hamed, M., Kasiem, N., Eid, Y., and Medhat, W. (2023).

"Customer Churn Prediction Using Apriori Algorithm and Ensemble Learning."

Proceedings of the 5th NILES Conference, 2023.

## 12. Author

**Tharika-SP**

GitHub: https://github.com/Tharika-SP
