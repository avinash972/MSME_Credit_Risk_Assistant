"""
PDF Report Generation Module
----------------------------
Generates clean, professional PDF credit risk assessment reports using ReportLab.
Includes executive summary, financial ratios, model predictions, financial health score,
SHAP risk drivers, actionable recommendations, and legal/academic disclaimer.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from io import BytesIO
from datetime import datetime
from typing import Dict, Any, List

def generate_pdf_report(
    business_name: str,
    raw_input: Dict[str, Any],
    prediction_result: Dict[str, Any],
    health_result: Dict[str, Any],
    shap_explanation: Dict[str, Any] = None,
    insights: List[Dict[str, str]] = None
) -> bytes:
    """
    Generates a PDF document in memory and returns bytes.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#1E3A8A'),
        alignment=TA_LEFT,
        fontName='Helvetica-Bold'
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#4B5563'),
        alignment=TA_LEFT,
        fontName='Helvetica'
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#1E3A8A'),
        fontName='Helvetica-Bold',
        spaceBefore=10,
        spaceAfter=6
    )
    
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#1F2937'),
        fontName='Helvetica'
    )
    
    disclaimer_style = ParagraphStyle(
        'DisclaimerText',
        parent=styles['Normal'],
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#6B7280'),
        fontName='Helvetica-Oblique'
    )
    
    story = []
    
    # 1. Header Title Banner
    story.append(Paragraph("AI-Based MSME Credit Risk Assessment Report", title_style))
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%B %d, %Y - %H:%M:%S')} | Business: <b>{business_name}</b>", subtitle_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#1E3A8A'), spaceAfter=12))
    
    # 2. Executive Summary Box
    risk_cat = prediction_result.get("risk_category", "UNKNOWN")
    health_score = health_result.get("total_score", 0.0)
    health_grade = health_result.get("grade", "N/A")
    probas = prediction_result.get("probabilities", {})
    
    if risk_cat == "LOW":
        risk_bg = colors.HexColor('#DCFCE7')
        risk_fg = colors.HexColor('#15803D')
    elif risk_cat == "MEDIUM":
        risk_bg = colors.HexColor('#FEF9C3')
        risk_fg = colors.HexColor('#A16207')
    else:
        risk_bg = colors.HexColor('#FEE2E2')
        risk_fg = colors.HexColor('#B91C1C')
        
    summary_data = [
        [
            Paragraph("<b>Predicted Risk Category:</b>", body_style),
            Paragraph(f"<font color='{risk_fg.hexval()}'><b>{risk_cat} RISK</b></font>", body_style),
            Paragraph("<b>Financial Health Score:</b>", body_style),
            Paragraph(f"<b>{health_score}/100</b> ({health_grade})", body_style)
        ],
        [
            Paragraph("<b>Probability Low:</b>", body_style),
            Paragraph(f"{probas.get('LOW', 0)}%", body_style),
            Paragraph("<b>Probability Medium:</b>", body_style),
            Paragraph(f"{probas.get('MEDIUM', 0)}%", body_style)
        ],
        [
            Paragraph("<b>Probability High:</b>", body_style),
            Paragraph(f"{probas.get('HIGH', 0)}%", body_style),
            Paragraph("<b>Model Pipeline Version:</b>", body_style),
            Paragraph("v1.0.0 (Calibrated)", body_style)
        ]
    ]
    
    summary_table = Table(summary_data, colWidths=[130, 140, 130, 140])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F9FAFB')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#E5E7EB')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#F3F4F6')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 12))
    
    # 3. Key Financial Ratios & Inputs Table
    story.append(Paragraph("Financial Inputs & Key Performance Ratios", section_heading))
    eng = prediction_result.get("engineered_features", {})
    
    ratios_data = [
        ["Financial Variable", "Value", "Engineered Indicator", "Value"],
        ["Annual Revenue", f"INR {raw_input.get('annual_revenue', 0):,.2f}", "Debt-to-Income (DTI)", f"{eng.get('dti_ratio', 0):.4f}"],
        ["Annual Expenses", f"INR {raw_input.get('annual_expenses', 0):,.2f}", "Net Profit", f"INR {eng.get('profit', 0):,.2f}"],
        ["Existing Debt", f"INR {raw_input.get('existing_debt', 0):,.2f}", "Profit Margin", f"{eng.get('profit_margin', 0)*100:.2f}%"],
        ["Requested Loan", f"INR {raw_input.get('requested_loan_amount', 0):,.2f}", "Loan-to-Income", f"{eng.get('loan_to_income', 0):.4f}"],
        ["Monthly Cash Flow", f"INR {raw_input.get('monthly_cash_flow', 0):,.2f}", "Cash Flow / Loan Ratio", f"{eng.get('cash_flow_to_loan', 0):.2f}"],
        ["Previous Defaults", f"{raw_input.get('previous_defaults', 0)}", "Credit Utilization", f"{raw_input.get('credit_utilization_ratio', 0)*100:.1f}%"]
    ]
    
    ratios_table = Table(ratios_data, colWidths=[140, 130, 140, 130])
    ratios_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E3A8A')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E5E7EB')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F9FAFB')]),
        ('PADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(ratios_table)
    story.append(Spacer(1, 12))
    
    # 4. SHAP Risk Drivers (Local Explainability)
    if shap_explanation and "top_feature_impacts" in shap_explanation:
        story.append(Paragraph("SHAP Explainability — Top Model Feature Drivers", section_heading))
        shap_table_data = [["Feature Name", "Feature Value", "SHAP Impact", "Directional Effect"]]
        
        for item in shap_explanation["top_feature_impacts"]:
            direction = "Pushes Toward HIGH Risk" if item["shap_value"] > 0 else "Pushes Toward LOW Risk"
            dir_color = "#B91C1C" if item["shap_value"] > 0 else "#15803D"
            shap_table_data.append([
                item["feature"],
                f"{item['feature_value']:,.2f}",
                f"{item['shap_value']:+.4f}",
                Paragraph(f"<font color='{dir_color}'><b>{direction}</b></font>", body_style)
            ])
            
        shap_table = Table(shap_table_data, colWidths=[140, 110, 100, 190])
        shap_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#374151')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E5E7EB')),
            ('PADDING', (0,0), (-1,-1), 5),
        ]))
        story.append(shap_table)
        story.append(Spacer(1, 12))
        
    # 5. Risk Improvement Insights
    if insights:
        story.append(Paragraph("Actionable Risk Improvement Insights", section_heading))
        for ins in insights:
            t_color = "#B91C1C" if ins.get("type") == "CRITICAL" else ("#15803D" if ins.get("type") == "POSITIVE" else "#A16207")
            insight_text = f"<b>[{ins.get('category')}]</b> <font color='{t_color}'><b>{ins.get('type')}</b></font>: {ins.get('observation')}<br/><i>Recommendation:</i> {ins.get('recommendation')}"
            story.append(Paragraph(insight_text, body_style))
            story.append(Spacer(1, 4))
            
    story.append(Spacer(1, 15))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#D1D5DB'), spaceAfter=8))
    
    # 6. Academic & Legal Disclaimer
    disclaimer_text = (
        "<b>ACADEMIC RESEARCH PROTOTYPE DISCLAIMER:</b> This assessment report is generated by an automated AI decision-support system "
        "developed for final-year B.Tech Computer Engineering research. It does NOT constitute financial, underwriting, or credit bureau authorization. "
        "It does NOT automatically approve or decline loans and must be reviewed by qualified financial institutions and human credit underwriters."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))
    
    doc.build(story)
    return buffer.getvalue()
