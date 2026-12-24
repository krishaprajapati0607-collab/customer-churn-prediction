import unittest
from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_churn_model.pkl"


def predict(customer):
    model = joblib.load(MODEL_PATH)
    input_data = pd.DataFrame([customer])
    input_data["TenureGroup"] = pd.cut(
        input_data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Regular", "Established", "Loyal"],
    )
    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])
    return prediction, probability


class ModelSmokeTests(unittest.TestCase):
    def setUp(self):
        self.base_customer = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 12,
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
            "MonthlyCharges": 70.35,
            "TotalCharges": 844.20,
        }

    def test_model_accepts_real_customer_input(self):
        prediction, probability = predict(self.base_customer)
        self.assertIn(prediction, (0, 1))
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_model_accepts_stable_customer_profile(self):
        customer = dict(self.base_customer)
        customer.update(
            {
                "tenure": 60,
                "Contract": "Two year",
                "PhoneService": "Yes",
                "InternetService": "DSL",
                "MonthlyCharges": 55.0,
                "TotalCharges": 3300.0,
            }
        )
        prediction, probability = predict(customer)
        self.assertIn(prediction, (0, 1))
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
