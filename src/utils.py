"""
Utility Functions and Helpers
-----------------------------
Validates user form inputs, formats currency values in INR format, and formats risk tags.
"""

from typing import Dict, Any, Tuple, List

def validate_msme_input_form(form_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validates form data before submission.
    
    Returns:
        (is_valid, error_messages)
    """
    errors = []
    
    business_name = str(form_data.get("business_name", "")).strip()
    if not business_name:
        errors.append("Business Name cannot be empty.")
        
    revenue = float(form_data.get("annual_revenue", 0.0))
    if revenue <= 0.0:
        errors.append("Annual Revenue must be greater than 0.")
        
    expenses = float(form_data.get("annual_expenses", 0.0))
    if expenses < 0.0:
        errors.append("Annual Expenses cannot be negative.")
        
    debt = float(form_data.get("existing_debt", 0.0))
    if debt < 0.0:
        errors.append("Existing Debt cannot be negative.")
        
    loan = float(form_data.get("requested_loan_amount", 0.0))
    if loan <= 0.0:
        errors.append("Requested Loan Amount must be greater than 0.")
        
    age = float(form_data.get("business_age", 0.0))
    if age < 0.0:
        errors.append("Business Age cannot be negative.")
        
    employees = int(form_data.get("num_employees", 0))
    if employees < 1:
        errors.append("Number of Employees must be at least 1.")
        
    return len(errors) == 0, errors

def format_inr(amount: float) -> str:
    """
    Formats numerical amount into Indian Rupee string (Lakhs/Crores or standard format).
    """
    if amount >= 10_000_000:
        return f"₹{amount / 10_000_000:.2f} Cr"
    elif amount >= 100_000:
        return f"₹{amount / 100_000:.2f} Lakh"
    else:
        return f"₹{amount:,.2f}"
