# Telco Customer Churn: Machine Learning Classification

**NV ProjectLab | AI Engineer | Task 2**

> 📸 **Add a cover image here**

## What Is Customer Churn?

Customer churn happens when a customer stops using a company's service. For a telecom company, this can mean cancelling an internet or phone contract.

Keeping a customer is usually cheaper than finding a new one. If a company knows who may leave, it can contact that customer early.

## 1. Project Overview

In this project, I use Python and Machine Learning to predict if a customer will leave a telecom company. This is a **binary classification** task: `Yes` (will leave) or `No` (will stay).

I built the project in this order:

1. First, I did all analysis and experiments in the notebook `churn_model.ipynb`.
2. Then, I moved the chosen solution into Python files in `src/`.
3. After that, I added tests in `tests/`.
4. Finally, I ran and checked everything in the VS Code terminal.

The final model is a tuned **Logistic Regression**. Logistic Regression is a classification algorithm, even though its name has the word "Regression".

## 2. Project Objectives

* Understand the dataset and its columns.
* Find and handle missing values and duplicate data.
* Explore the relationship between customer features and churn.
* Create new features.
* Train and compare classification models.
* Tune the best model and its threshold.
* Save the model and use it for new predictions.
* Test the code and present the results clearly.

## 3. Dataset Description

**Dataset Name:** Telco Customer Churn

**Source:** [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

**Number of Records:** 7,043 customers

**Number of Columns:** 21

**Target Variable:** Churn

### Dataset Columns

| Column | Description |
|---|---|
| customerID | Unique customer identifier |
| gender | Customer gender |
| SeniorCitizen | Senior citizen status (0 = No, 1 = Yes) |
| Partner | Has a partner |
| Dependents | Has dependents |
| tenure | Number of months as a customer |
| PhoneService | Has phone service |
| MultipleLines | Has multiple lines |
| InternetService | DSL, Fiber optic or No |
| OnlineSecurity | Has online security |
| OnlineBackup | Has online backup |
| DeviceProtection | Has device protection |
| TechSupport | Has technical support |
| StreamingTV | Has TV streaming |
| StreamingMovies | Has movie streaming |
| Contract | Month-to-month, One year or Two year |
| PaperlessBilling | Uses paperless billing |
| PaymentMethod | Payment method |
| MonthlyCharges | Monthly payment |
| TotalCharges | Total payment |
| Churn | Did the customer leave? (Yes / No) |

## 4. Tools & Technologies

* Python 3.14.3
* Jupyter Notebook
* Pandas and NumPy
* Matplotlib and Seaborn
* Scikit-learn 1.10
* Joblib
* Pytest 9.2.0
* Git, GitHub and GitHub Actions

## 5. Project Structure

```text
NVProjectlab_TASK2_ML_churn_model/
│
├── .github/workflows/ci.yml
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   └── telco_churn_final_model.joblib
├── reports/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── plots.py
│   └── predict.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_predict.py
│   ├── test_reproducibility.py
│   └── test_selection.py
├── .gitignore
├── churn_model.ipynb
├── pytest.ini
├── requirements.txt
└── README.md
```

## 6. Data Understanding

I started in the notebook:

```python
df = pd.read_csv(DATA_PATH)
print(df.shape)
display(df.head())
df.info()
display(df.describe(include="all").T)
print(df["Churn"].value_counts())
```

* The dataset has 7,043 rows and 21 columns.
* It has numerical and categorical data.
* `TotalCharges` should be a number, but it was read as text.
* 5,174 customers stayed (73.46%) and 1,869 left (26.54%).

The data is **imbalanced**, so Accuracy alone is not enough.

## 7. Data Cleaning

### Missing Values

At first, no missing values were visible. But `TotalCharges` had **11 empty strings**.

```python
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
```

**Decision:** all 11 customers have `tenure = 0`, so they have not paid any total charges yet. I replaced the missing values with 0.

### Duplicate Records

No duplicate rows were found.

### Categorical Values

No unexpected values were found. I kept `No internet service` and `No phone service` as separate categories.

### Customer ID

`customerID` does not help the prediction, so I removed it from the model features.

## 8. Exploratory Data Analysis (EDA)

### Challenge 1: How many customers left?

![Churn distribution](reports/figures/churn_distribution.png)

**Insight:** About one of every four customers left.

### Challenge 2: Is contract type related to churn?

| Contract | Churn rate |
|---|---|
| Month-to-month | 42.7% |
| One year | 11.3% |
| Two year | 2.8% |

![Churn by contract](reports/figures/churn_contract.png)

**Insight:** Customers with monthly contracts leave much more often.

### Challenge 3: Do new customers leave more often?

| Churn | Median tenure |
|---|---|
| No | 38 months |
| Yes | 10 months |

![Churn by tenure](reports/figures/churn_tenure.png)

**Insight:** Customers who left usually had a shorter tenure.

### Challenge 4: Do higher monthly charges matter?

| Churn | Mean monthly charges |
|---|---|
| No | 61.27 |
| Yes | 74.44 |

![Monthly charges](reports/figures/monthly_churn.png)

**Insight:** Customers who left paid more per month on average.

### Challenge 5: Does internet service matter?

| Internet service | Churn rate |
|---|---|
| Fiber optic | 41.9% |
| DSL | 19.0% |
| No internet | 7.4% |

![Internet service](reports/figures/churn_rate_by_internet_services.png)

**Insight:** Fiber optic customers have the highest churn rate.

### Challenge 6: Does payment method matter?

| Payment method | Churn rate |
|---|---|
| Electronic check | 45.3% |
| Mailed check | 19.1% |
| Bank transfer (automatic) | 16.7% |
| Credit card (automatic) | 15.2% |

![Payment method](reports/figures/churn_rate_by_payment_method.png)

**Insight:** Electronic check users leave much more often.

### Challenge 7: Does technical support matter?

| Tech support | Churn rate |
|---|---|
| No | 41.6% |
| Yes | 15.2% |
| No internet service | 7.4% |

![Tech support](reports/figures/churn_rate_by_tech_support.png)

**Insight:** Among internet customers, those without tech support leave more often.

### Challenge 8: Are numerical columns related?

![Correlation matrix](reports/figures/correlation_matrix.png)

**Insight:** `SeniorCitizen`, `tenure` and `MonthlyCharges` have only weak relationships.

These results show connections. They do not prove causes.

## 9. Feature Engineering

| Feature | Description |
|---|---|
| TotalServices | Number of `Yes` values in 8 service columns |
| TenureGroup | 0–12, 13–24, 25–48 and 49–72 months |
| AverageMonthlySpend | `TotalCharges / tenure` |

For `tenure = 0`, `AverageMonthlySpend` is empty at first. The preprocessing step fills it later.

## 10. Train/Test Split

I used 80% of the data for training and 20% for testing, with `random_state=42` and `stratify=y`.

| Part | Records |
|---|---|
| Train | 5,634 |
| Test | 1,409 |

Stratify keeps the same churn ratio in both parts.

## 11. Data Preprocessing

| Columns | Steps |
|---|---|
| 6 numerical | Median imputation, StandardScaler |
| 16 categorical | Most frequent imputation, OneHotEncoder |

First, I did the steps one by one in the notebook. Then I joined them with `ColumnTransformer` and `Pipeline`. The pipeline learns only from the training data, which prevents data leakage. After encoding, there are 51 columns.

## 12. Baseline and Model Comparison

`DummyClassifier` always predicts `No`. It has 73.46% accuracy, but it finds no leaving customers.

| Model (test data) | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 79.91% | 65.32% | 51.87% | 57.82% |
| Random Forest | 78.35% | 61.62% | 48.93% | 54.55% |
| KNN | 75.51% | 53.77% | 55.35% | 54.55% |
| SVM | 78.92% | 64.64% | 45.45% | 53.38% |
| Decision Tree | 73.67% | 50.38% | 53.48% | 51.88% |
| DummyClassifier | 73.46% | 0.00% | 0.00% | 0.00% |

![Model comparison](reports/figures/comparison_ml_models.png)

## 13. Cross-Validation

I used 5-fold Stratified Cross-Validation on the training data.

**Problem:** at first, Precision, Recall and F1 were `NaN`, because the target uses `"Yes"` and `"No"`.

**Solution:** I set `pos_label="Yes"` with `make_scorer`.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.8055 | 0.6667 | 0.5344 | 0.5926 |
| SVM | 0.8010 | 0.6800 | 0.4756 | 0.5593 |
| KNN | 0.7677 | 0.5639 | 0.5492 | 0.5563 |
| Random Forest | 0.7890 | 0.6350 | 0.4836 | 0.5489 |
| Decision Tree | 0.7318 | 0.4956 | 0.5070 | 0.5010 |

**Insight:** Logistic Regression had the best F1-score, so I chose it for tuning.

## 14. Hyperparameter Tuning

`GridSearchCV` tested `C` = 0.01, 0.1, 1, 10, 100 and `class_weight` = None, balanced.

* **Best parameters:** `C=0.01`, `class_weight="balanced"`
* **CV F1-score:** improved from 0.5926 to 0.6295

## 15. Threshold Optimization

The default threshold is 0.5. I tested other values using only the training data and chose the one with the best F1-score: **0.5483**.

![Threshold](reports/figures/threshold.png)

| Test metric | Threshold 0.5 | Threshold 0.5483 |
|---|---|---|
| Accuracy | 74.45% | 75.94% |
| Precision | 51.22% | 53.40% |
| Recall | 78.34% | 73.53% |
| F1-score | 61.95% | 61.87% |

**Insight:** The new threshold gives fewer false alarms, but it misses more leaving customers.

## 16. Final Model Results

| Metric | Result |
|---|---|
| Accuracy | 75.94% |
| Precision | 53.40% |
| Recall | 73.53% |
| F1-score | 61.87% |
| ROC-AUC | 0.8405 |

| | Predicted No | Predicted Yes |
|---|---|---|
| Actual No | 795 | 240 |
| Actual Yes | 99 | 275 |

![Confusion matrix](reports/figures/confusion_matrix_optimized_threshold.png)
![ROC curve](reports/figures/roc_curve.png)

**Insight:** The model found 275 of 374 leaving customers in the test data.

### Model Interpretation

* **Higher churn:** month-to-month contract, 0–12 months tenure, fiber optic, electronic check, no online security.
* **Lower churn:** long tenure, two-year contract, DSL, online security, no paperless billing.

## 17. Python Source Code

After the notebook, I organized the solution in `src/`.

| File | What it does |
|---|---|
| `data.py` | Loads, cleans and splits the data |
| `features.py` | Creates features and the preprocessing pipeline |
| `train.py` | Trains, tunes and saves the model and threshold |
| `evaluate.py` | Calculates metrics and saves results |
| `plots.py` | Creates model charts |
| `predict.py` | Predicts churn for new customers |

## 18. Running the Code in the Terminal

The commands are for Windows PowerShell. Run them in the main project folder.

### Step 1: Activate the virtual environment

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

> 📸 **Add screenshot here:** activated `(.venv)`

### Step 2: Install the libraries

```powershell
python -m pip install -r requirements.txt
python -m pip install seaborn jupyter
```

> 📸 **Add screenshot here:** installation result

### Step 3: Train the model

```powershell
python -m src.train
```

Expected result:

```text
Best parameters: {'classifier__C': 0.01, 'classifier__class_weight': 'balanced'}
Best CV F1-score: 0.6295
Optimal threshold: 0.5483
```

> 📸 **Add screenshot here:** training output

### Step 4: Evaluate the model

```powershell
python -m src.evaluate
```

This creates `metrics.json`, `predictions.csv` and `confusion_matrix.csv` in `reports/`.

> 📸 **Add screenshot here:** evaluation output

### Step 5: Create the charts

```powershell
python -m src.plots
```

> 📸 **Add screenshot here:** plots output

### Step 6: Make an example prediction

```powershell
python -m src.predict
```

Expected result:

```text
   Churn_Probability Predicted_Churn
0           0.132381              No
```

> 📸 **Add screenshot here:** prediction output

## 19. Key Findings & Insights

* Month-to-month customers had a higher churn rate (42.7%) than two-year customers (2.8%).
* Customers who left had a shorter median tenure (10 months).
* Fiber optic and electronic check customers had high churn rates.
* Logistic Regression had the best cross-validation F1-score.
* The final model finds 73.5% of leaving customers in the test data.

## 20. Testing

This project uses **pytest**. There are 8 tests. They check:

* Data loading and the numeric type of `TotalCharges`.
* Train/test split: no rows are lost and both classes exist.
* `Churn` and `customerID` are not model features.
* Predictions are returned for new customers.
* The same data gives the same results.

### Run the Tests Locally

```powershell
python -m pytest -v
```

The successful test run shows:

```text
8 passed
```

### Local Test Result

> 📸 **Add screenshot here:** all 8 tests passed

### GitHub Actions

The workflow in `.github/workflows/ci.yml` runs the tests with Python 3.11 when code is pushed or a pull request is opened on `main` or `master`.

> 📸 **Add screenshot here:** GitHub Actions result

## 21. Limitations

* About half of the customers marked as "will leave" actually stayed.
* The first model comparison used the test data, so the final result may be a little optimistic.
* The separate effect of the new features was not measured.

## 22. Conclusion

In this project, I built a churn classification model, from data cleaning to tested Python code. Contract type, tenure, internet service and payment method were related to churn. The final Logistic Regression model reached a ROC-AUC of 0.8405. These results show relationships, but they do not prove causes.

## 23. How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/ismayilovagulnar776-beep/NVProjectlab_TASK2_ML_churn_model.git
cd NVProjectlab_TASK2_ML_churn_model
```

2. Create the environment and install the libraries (Section 18, Steps 1 and 2).

3. Open the notebook and run all cells:

```bash
jupyter notebook churn_model.ipynb
```

4. Run the code (Section 18, Steps 3–6).

5. Run the tests:

```bash
python -m pytest -v
```

## Author

Gulnar Ismayilova  
NV ProjectLab, AI Engineer, Task 2
