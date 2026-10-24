"""
Unit Tests for Prediction & Scenario Analysis Engine
"""

import pytest
from src.predict import predict_msme_risk
from src.scenario import run_what_if_scenario

@pytest.fixture
def sample_msme_input():
    return {
        "business_name": "Test Enterprise",
        "business_age": 8.0,
        "annual_revenue": 15000000.0,
        "annual_expenses": 10000000.0,
        "existing_debt": 2000000.0,
        "requested_loan_amount": 3000000.0,
        "monthly_cash_flow": 300000.0,
        "num_employees": 25,
        "credit_history_months": 72,
        "previous_defaults": 0,
        "repayment_history_score": 95.0,
        "credit_utilization_ratio": 0.25
    }

def test_predict_msme_risk(sample_msme_input):
    result = predict_msme_risk(sample_msme_input)
    
    assert "risk_category" in result
    assert result["risk_category"] in ["LOW", "MEDIUM", "HIGH"]
    assert "probabilities" in result
    assert sum(result["probabilities"].values()) == pytest.approx(100.0, rel=1e-1)

def test_scenario_analysis(sample_msme_input):
    modified = {
        "existing_debt": 500000.0, # Reduce debt significantly
        "annual_revenue": 25000000.0 # Increase revenue
    }
    
    scenario_res = run_what_if_scenario(sample_msme_input, modified)
    
    assert "original" in scenario_res
    assert "scenario" in scenario_res
    assert "deltas" in scenario_res
    assert scenario_res["scenario"]["financial_health_score"] >= scenario_res["original"]["financial_health_score"]
