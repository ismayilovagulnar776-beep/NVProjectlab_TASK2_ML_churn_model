import pandas as pd
import pytest


@pytest.fixture
def synthetic_telco_df():
    """Testlər üçün kiçik Telco Customer Churn datası."""

    rows = []

    for i in range(40):
        churn = "Yes" if i % 2 == 0 else "No"

        rows.append({
            "customerID": f"CUST{i:04d}",
            "gender": "Female" if i % 2 == 0 else "Male",
            "SeniorCitizen": i % 2,
            "Partner": "Yes" if i % 3 == 0 else "No",
            "Dependents": "Yes" if i % 4 == 0 else "No",
            "tenure": (i % 36) + 1,
            "PhoneService": "Yes",
            "MultipleLines": "Yes" if i % 3 == 0 else "No",
            "InternetService": "Fiber optic" if i % 2 == 0 else "DSL",
            "OnlineSecurity": "Yes" if i % 3 == 0 else "No",
            "OnlineBackup": "Yes" if i % 4 == 0 else "No",
            "DeviceProtection": "Yes" if i % 5 == 0 else "No",
            "TechSupport": "Yes" if i % 3 == 0 else "No",
            "StreamingTV": "Yes" if i % 2 == 0 else "No",
            "StreamingMovies": "No" if i % 2 == 0 else "Yes",
            "Contract": "Month-to-month" if i % 2 == 0 else "One year",
            "PaperlessBilling": "Yes" if i % 2 == 0 else "No",
            "PaymentMethod": (
                "Electronic check" if i % 2 == 0
                else "Mailed check"
            ),
            "MonthlyCharges": 50.0 + i,
            "TotalCharges": float((50 + i) * ((i % 36) + 1)),
            "Churn": churn,
        })

    return pd.DataFrame(rows)
