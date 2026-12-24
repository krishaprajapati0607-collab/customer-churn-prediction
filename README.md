# Customer Churn Prediction

A complete end-to-end machine learning project that predicts whether a telecom customer is likely to leave.

## Project phases

1. Project setup and dataset
2. Data cleaning with Pandas
3. Exploratory data analysis
4. Feature engineering
5. Train-test split
6. Six machine learning algorithms
7. Model performance comparison
8. Pipeline and GridSearchCV
9. Best model saved for deployment
10. Streamlit dashboard
11. Real-customer prediction testing
12. Git and GitHub documentation

## Run the application

```powershell
.\venv\Scripts\Activate.ps1
python -m streamlit run app\app.py
```

Open `http://localhost:8501`.

## Run the prediction test

```powershell
python -m unittest tests/test_model.py
```

## Main files

- `dataset/customer_data.csv` - original dataset
- `dataset/cleaned_customer_data.csv` - cleaned dataset
- `notebooks/` - analysis and model training notebooks
- `models/best_churn_model.pkl` - deployed optimized model
- `models/model_comparison.csv` - model comparison results
- `app/app.py` - Streamlit dashboard
- `tests/test_model.py` - real-input smoke tests

## Model features

The deployed model accepts customer demographics, services, contract details, tenure, monthly charges, and total charges. `TenureGroup` is derived from tenure and must remain aligned with the training pipeline.
