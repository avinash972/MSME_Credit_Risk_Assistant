"""
Unit Tests for SQLite Database Storage Layer
"""

import pytest
import os
from pathlib import Path
from src.database import (
    init_db,
    save_assessment_record,
    fetch_all_assessments,
    delete_assessment_record,
    fetch_dashboard_summary_stats
)

TEST_DB_PATH = Path("data/test_msme.db")

@pytest.fixture(autouse=True)
def cleanup_test_db():
    if TEST_DB_PATH.exists():
        os.remove(TEST_DB_PATH)
    yield
    if TEST_DB_PATH.exists():
        os.remove(TEST_DB_PATH)

def test_database_crud_operations():
    init_db(TEST_DB_PATH)
    
    raw_input = {
        "business_age": 5.0,
        "annual_revenue": 8000000.0,
        "annual_expenses": 5000000.0,
        "existing_debt": 1000000.0,
        "requested_loan_amount": 2000000.0,
        "monthly_cash_flow": 200000.0,
        "num_employees": 12,
        "credit_history_months": 48,
        "previous_defaults": 0,
        "repayment_history_score": 92.0,
        "credit_utilization_ratio": 0.3
    }
    pred_res = {
        "risk_category": "LOW",
        "probabilities": {"LOW": 85.0, "MEDIUM": 12.0, "HIGH": 3.0}
    }
    health_res = {
        "total_score": 88.5
    }
    
    # Insert
    bid = save_assessment_record(
        "Alpha Textiles",
        raw_input,
        pred_res,
        health_res,
        db_path=TEST_DB_PATH
    )
    assert bid > 0
    
    # Fetch
    records = fetch_all_assessments(db_path=TEST_DB_PATH)
    assert len(records) == 1
    assert records[0]["business_name"] == "Alpha Textiles"
    assert records[0]["risk_category"] == "LOW"
    
    # Stats
    stats = fetch_dashboard_summary_stats(db_path=TEST_DB_PATH)
    assert stats["total_assessments"] == 1
    assert stats["risk_distribution"]["LOW"] == 1
    
    # Delete
    deleted = delete_assessment_record(bid, db_path=TEST_DB_PATH)
    assert deleted is True
    assert len(fetch_all_assessments(db_path=TEST_DB_PATH)) == 0
