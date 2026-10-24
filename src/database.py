"""
Database Storage Layer (SQLite)
------------------------------
Manages persistent storage of MSME business profiles, financial input records, and historical credit risk assessments.
Uses parameterized queries to prevent SQL injection vulnerabilities.
"""

import sqlite3
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from src.config import DATABASE_PATH

def get_db_connection(db_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    """
    Returns SQLite database connection with row factory set to sqlite3.Row.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: Path = DATABASE_PATH) -> None:
    """
    Initializes database schema tables if they do not already exist.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    # 1. Businesses Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS businesses (
            business_id INTEGER PRIMARY KEY AUTOINCREMENT,
            business_name TEXT NOT NULL,
            business_age REAL NOT NULL,
            num_employees INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # 2. Financial Data Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS financial_data (
            financial_id INTEGER PRIMARY KEY AUTOINCREMENT,
            business_id INTEGER NOT NULL,
            annual_revenue REAL NOT NULL,
            annual_expenses REAL NOT NULL,
            existing_debt REAL NOT NULL,
            requested_loan_amount REAL NOT NULL,
            monthly_cash_flow REAL NOT NULL,
            credit_history_months INTEGER NOT NULL,
            previous_defaults INTEGER NOT NULL,
            repayment_history_score REAL NOT NULL,
            credit_utilization_ratio REAL NOT NULL,
            FOREIGN KEY (business_id) REFERENCES businesses (business_id) ON DELETE CASCADE
        )
    """)
    
    # 3. Predictions Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            business_id INTEGER NOT NULL,
            risk_category TEXT NOT NULL,
            probability_low REAL NOT NULL,
            probability_medium REAL NOT NULL,
            probability_high REAL NOT NULL,
            financial_health_score REAL NOT NULL,
            model_version TEXT NOT NULL,
            raw_input_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (business_id) REFERENCES businesses (business_id) ON DELETE CASCADE
        )
    """)
    
    conn.commit()
    conn.close()

def save_assessment_record(
    business_name: str,
    raw_input: Dict[str, Any],
    prediction_result: Dict[str, Any],
    health_result: Dict[str, Any],
    model_version: str = "1.0.0",
    db_path: Path = DATABASE_PATH
) -> int:
    """
    Saves business details, financial data, and prediction record into SQLite database.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    try:
        # Insert business
        cursor.execute(
            "INSERT INTO businesses (business_name, business_age, num_employees) VALUES (?, ?, ?)",
            (business_name, raw_input["business_age"], raw_input["num_employees"])
        )
        business_id = cursor.lastrowid
        
        # Insert financial_data
        cursor.execute(
            """INSERT INTO financial_data 
               (business_id, annual_revenue, annual_expenses, existing_debt, requested_loan_amount,
                monthly_cash_flow, credit_history_months, previous_defaults, repayment_history_score, credit_utilization_ratio)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                business_id,
                raw_input["annual_revenue"],
                raw_input["annual_expenses"],
                raw_input["existing_debt"],
                raw_input["requested_loan_amount"],
                raw_input["monthly_cash_flow"],
                raw_input["credit_history_months"],
                raw_input["previous_defaults"],
                raw_input["repayment_history_score"],
                raw_input["credit_utilization_ratio"]
            )
        )
        
        probas = prediction_result.get("probabilities", {})
        # Insert prediction
        cursor.execute(
            """INSERT INTO predictions
               (business_id, risk_category, probability_low, probability_medium, probability_high,
                financial_health_score, model_version, raw_input_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                business_id,
                prediction_result["risk_category"],
                probas.get("LOW", 0.0),
                probas.get("MEDIUM", 0.0),
                probas.get("HIGH", 0.0),
                health_result["total_score"],
                model_version,
                json.dumps(raw_input)
            )
        )
        
        conn.commit()
        return business_id
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()

def fetch_all_assessments(db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    """
    Fetches all historical assessment summary records.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    query = """
        SELECT 
            b.business_id,
            b.business_name,
            b.business_age,
            b.num_employees,
            f.annual_revenue,
            f.requested_loan_amount,
            p.prediction_id,
            p.risk_category,
            p.probability_low,
            p.probability_medium,
            p.probability_high,
            p.financial_health_score,
            p.model_version,
            p.raw_input_json,
            p.created_at
        FROM businesses b
        JOIN financial_data f ON b.business_id = f.business_id
        JOIN predictions p ON b.business_id = p.business_id
        ORDER BY p.created_at DESC
    """
    cursor.execute(query)
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for row in rows:
        results.append(dict(row))
    return results

def delete_assessment_record(business_id: int, db_path: Path = DATABASE_PATH) -> bool:
    """
    Deletes assessment record by business_id.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM businesses WHERE business_id = ?", (business_id,))
    conn.commit()
    rows_affected = cursor.rowcount
    conn.close()
    return rows_affected > 0

def fetch_dashboard_summary_stats(db_path: Path = DATABASE_PATH) -> Dict[str, Any]:
    """
    Computes dashboard summary statistics from SQLite database.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) as total FROM predictions")
    total_assessments = cursor.fetchone()["total"]
    
    cursor.execute("""
        SELECT risk_category, COUNT(*) as count 
        FROM predictions 
        GROUP BY risk_category
    """)
    risk_rows = cursor.fetchall()
    dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    for r in risk_rows:
        dist[r["risk_category"]] = r["count"]
        
    cursor.execute("SELECT AVG(financial_health_score) as avg_health FROM predictions")
    row = cursor.fetchone()
    avg_health = float(np.round(row["avg_health"], 1)) if row["avg_health"] is not None else 0.0
    
    conn.close()
    return {
        "total_assessments": total_assessments,
        "risk_distribution": dist,
        "average_financial_health": avg_health
    }
