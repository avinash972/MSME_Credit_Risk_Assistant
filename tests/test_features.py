"""
Unit Tests for Feature Engineering Module
"""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import add_financial_features

def test_add_financial_features_dict():
    sample_input = {
        "annual_revenue": 10000000.0,
        "annual_expenses": 7500000.0,
        "existing_debt": 2000000.0,
        "requested_loan_amount": 3000000.0,
        "monthly_cash_flow": 150000.0
    }
    
    res = add_financial_features(sample_input)
    
    assert res["dti_ratio"] == 0.2
    assert res["profit"] == 2500000.0
    assert res["profit_margin"] == 0.25
    assert res["loan_to_income"] == 0.3
    assert res["debt_ratio"] == 0.2
    assert res["cash_flow_margin"] == 0.18

def test_division_by_zero_handling():
    zero_revenue_input = {
        "annual_revenue": 0.0,
        "annual_expenses": 50000.0,
        "existing_debt": 100000.0,
        "requested_loan_amount": 0.0,
        "monthly_cash_flow": 0.0
    }
    
    res = add_financial_features(zero_revenue_input)
    assert not np.isnan(res["dti_ratio"])
    assert not np.isinf(res["dti_ratio"])
    assert not np.isnan(res["profit_margin"])
