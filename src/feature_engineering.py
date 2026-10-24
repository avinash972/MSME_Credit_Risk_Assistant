"""
MSME Financial Feature Engineering Module
----------------------------------------
Computes key financial ratios and indicators required for MSME credit risk modeling.
Safely handles division by zero, missing inputs, and boundary conditions.
"""

import pandas as pd
import numpy as np
from typing import Dict, Union

def add_financial_features(data: Union[pd.DataFrame, Dict[str, float]]) -> Union[pd.DataFrame, Dict[str, float]]:
    """
    Computes engineered financial indicators for pandas DataFrame or single dictionary.
    """
    is_dict = isinstance(data, dict)
    df = pd.DataFrame([data]) if is_dict else data.copy()

    # 1. Revenue, Expense, Debt, Loan safeguards
    revenue = np.maximum(df["annual_revenue"].values, 1.0)
    expenses = df["annual_expenses"].values
    debt = np.maximum(df["existing_debt"].values, 0.0)
    loan = np.maximum(df["requested_loan_amount"].values, 1.0)
    cash_flow_annual = df["monthly_cash_flow"].values * 12.0

    # 2. Financial Indicators Calculation
    # Debt-to-Income (DTI)
    df["dti_ratio"] = np.round(debt / revenue, 4)
    
    # Net Profit & Profit Margin
    profit = revenue - expenses
    df["profit"] = np.round(profit, 2)
    df["profit_margin"] = np.round(profit / revenue, 4)
    
    # Loan-to-Income Ratio
    df["loan_to_income"] = np.round(loan / revenue, 4)
    
    # Debt Ratio (Debt to Revenue)
    df["debt_ratio"] = np.round(debt / revenue, 4)
    
    # Cash Flow Indicators
    df["cash_flow_to_loan"] = np.round(cash_flow_annual / loan, 4)
    df["cash_flow_margin"] = np.round(cash_flow_annual / revenue, 4)

    if is_dict:
        return df.to_dict(orient="records")[0]
    return df
