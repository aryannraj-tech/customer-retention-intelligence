# Customer Retention Intelligence

An end-to-end data science project that analyses customer
behaviour, identifies churn patterns and predicts customers
who may require retention support.

## Dashboard Preview

![Dashboard Overview](reports/dashboard_overview.png)

## Dataset

IBM Telco Customer Churn dataset.

- 7,043 customer records
- 21 original columns
- 5,174 retained customers
- 1,869 lost customers
- 26.54% churn rate

## Technologies Used

- Python
- Pandas and NumPy
- SQL and SQLite
- Matplotlib and Seaborn
- Scikit-learn
- Plotly
- Streamlit
- Jupyter Notebook

## Project Workflow

1. Data collection and cleaning
2. Exploratory data analysis
3. SQL-based business analysis
4. Feature preprocessing
5. Machine learning model training
6. Cross-validation and threshold tuning
7. Model evaluation and explainability
8. Interactive dashboard development

## Model Comparison

Five-fold cross-validation results on training data:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.4% | 78.5% |
| Precision | 65.8% | 62.4% |
| Recall | 54.8% | 48.0% |
| F1 Score | 0.598 | 0.543 |
| ROC AUC | 0.846 | 0.821 |

Logistic Regression was selected as the final model.

Reducing the classification threshold from 0.5 to 0.3
increased cross-validated recall from 54.8% to 76.3%,
with a trade-off in precision.

## Final Test Performance

Evaluated on 1,409 held-out customers.

| Metric | Result |
|---|---:|
| Accuracy | 75% |
| Precision | 52% |
| Recall | 75% |
| F1 Score | 0.62 |
| ROC AUC | 0.842 |

![Model Performance](reports/model_performance.png)

## Customer Risk Prediction

The interactive dashboard generates estimated churn
probabilities and flags customers for retention review.

![Risk Prediction](reports/risk_prediction.png)

## Key Business Insights

- Month-to-month customers show higher churn rates.
- Customers with shorter tenure tend to leave more frequently.
- Contract type and internet service are associated with churn.
- Retention teams could prioritise customers flagged by the model.

## Limitations

This is an educational project using historical sample data.
Model associations do not establish causation. Predictions
are not validated for live commercial use.

## How to Run

Use Python 3.12 and install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from the original source:
https://github.com/IBM/telco-customer-churn-on-icp4d

Save the CSV as `data/customers.csv` and execute the
notebooks in numerical order to generate the required
cleaned data, reports and trained model.

Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Author

Aryan Raj