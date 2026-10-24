"""
Unit Tests for Data Preprocessing Module
"""

import pytest
import pandas as pd
import numpy as np
from src.preprocessing import validate_raw_inputs, build_preprocessing_pipeline
from src.config import ALL_INPUT_FEATURES

def test_validate_raw_inputs():
    df = pd.DataFrame([
        {
            "business_age": -5.0, # invalid negative
            "annual_revenue": 1000000.0,
            "repayment_history_score": 150.0 # out of range > 100
        },
        {
            "business_age": 10.0,
            "annual_revenue": 5000000.0,
            "repayment_history_score": 85.0
        },
        {
            "business_age": 10.0,
            "annual_revenue": 5000000.0,
            "repayment_history_score": 85.0 # duplicate row
        }
    ])
    
    df_clean = validate_raw_inputs(df)
    assert len(df_clean) == 2 # duplicate dropped
    assert df_clean.iloc[0]["business_age"] == 0.0 # negative clipped
    assert df_clean.iloc[0]["repayment_history_score"] == 100.0 # score capped at 100

def test_preprocessing_pipeline():
    df = pd.DataFrame([{
        "business_age": 5.0,
        "annual_revenue": 5000000.0,
        "annual_expenses": 3500000.0,
        "existing_debt": 1000000.0,
        "requested_loan_amount": 1500000.0,
        "monthly_cash_flow": 100000.0,
        "num_employees": 15,
        "credit_history_months": 36,
        "previous_defaults": 0,
        "repayment_history_score": 90.0,
        "credit_utilization_ratio": 0.35,
        "dti_ratio": 0.2,
        "profit": 1500000.0,
        "profit_margin": 0.3,
        "loan_to_income": 0.3,
        "debt_ratio": 0.2,
        "cash_flow_to_loan": 0.8,
        "cash_flow_margin": 0.24
    }])
    
    pipe = build_preprocessing_pipeline(ALL_INPUT_FEATURES)
    transformed = pipe.fit_transform(df)
    
    assert transformed.shape == (1, len(ALL_INPUT_FEATURES))
    assert not np.isnan(transformed).any()
