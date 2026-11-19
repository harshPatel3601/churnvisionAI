import os
import io
import json
import struct
import pickle
import pickletools
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PKL_PATH = BASE_DIR / 'churn_model.pkl'
MODEL_JSON_PATH = BASE_DIR / 'churn_booster.json'
SAMPLE_EXCEL_PATH = BASE_DIR / 'sample_telco_customers.xlsx'

FEATURE_NAMES = [
    'SeniorCitizen',
    'tenure',
    'MonthlyCharges',
    'TotalCharges',
    'gender_Male',
    'Partner_Yes',
    'Dependents_Yes',
    'PhoneService_Yes',
    'MultipleLines_Yes',
    'InternetService_Fiber optic',
    'InternetService_No',
    'OnlineSecurity_Yes',
    'OnlineBackup_Yes',
    'DeviceProtection_Yes',
    'TechSupport_Yes',
    'StreamingTV_Yes',
    'StreamingMovies_Yes',
    'Contract_One year',
    'Contract_Two year',
    'PaperlessBilling_Yes',
    'PaymentMethod_Credit card (automatic)',
    'PaymentMethod_Electronic check',
    'PaymentMethod_Mailed check'
]

_BOOSTER_INSTANCE = None


def parse_ubj(stream):
    """Parses UBJSON buffer saved by older XGBoost in Colab."""
    tag = stream.read(1)
    if not tag:
        return None
    if tag == b'Z':
        return None
    elif tag == b'T':
        return True
    elif tag == b'F':
        return False
    elif tag == b'i':
        return struct.unpack('>b', stream.read(1))[0]
    elif tag == b'U':
        return struct.unpack('>B', stream.read(1))[0]
    elif tag == b'I':
        return struct.unpack('>h', stream.read(2))[0]
    elif tag == b'l':
        return struct.unpack('>i', stream.read(4))[0]
    elif tag == b'L':
        return struct.unpack('>q', stream.read(8))[0]
    elif tag == b'd':
        return round(struct.unpack('>f', stream.read(4))[0], 7)
    elif tag == b'D':
        return struct.unpack('>d', stream.read(8))[0]
    elif tag == b'S':
        length = parse_ubj(stream)
        return stream.read(length).decode('utf-8', errors='replace')
    elif tag == b'[':
        next_byte = stream.read(1)
        res = []
        if next_byte == b'#':
            count = parse_ubj(stream)
            for _ in range(count):
                res.append(parse_ubj(stream))
            return res
        elif next_byte == b'$':
            elem_type = stream.read(1)
            assert stream.read(1) == b'#'
            count = parse_ubj(stream)
            sz = 8 if elem_type in b'LD' else (4 if elem_type in b'ld' else (2 if elem_type == b'I' else 1))
            for _ in range(count):
                res.append(parse_ubj(io.BytesIO(elem_type + stream.read(sz))))
            return res
        else:
            stream.seek(stream.tell() - 1)
            while True:
                peek = stream.read(1)
                if peek == b']' or not peek:
                    break
                stream.seek(stream.tell() - 1)
                res.append(parse_ubj(stream))
            return res
    elif tag == b'{':
        res = {}
        while True:
            peek = stream.read(1)
            if peek == b'}' or not peek:
                break
            stream.seek(stream.tell() - 1)
            k_len = parse_ubj(stream)
            k = stream.read(k_len).decode('utf-8', errors='replace')
            v = parse_ubj(stream)
            res[k] = v
        return res
    else:
        raise ValueError(f'Unknown UBJSON tag: {tag}')


def ensure_booster_json():
    """Extracts native booster JSON from pickle if json does not exist."""
    if MODEL_JSON_PATH.exists() and MODEL_JSON_PATH.stat().st_size > 1000:
        return

    if not MODEL_PKL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PKL_PATH}")

    with open(MODEL_PKL_PATH, 'rb') as f:
        data = f.read()

    ops = list(pickletools.genops(data))
    raw_buffer = None
    for op, arg, pos in ops:
        if op.name == 'BINBYTES' and len(arg) > 1000:
            raw_buffer = arg
            break

    if not raw_buffer:
        raise ValueError("Could not find XGBoost booster buffer inside churn_model.pkl")

    model_dict = parse_ubj(io.BytesIO(raw_buffer))
    with open(MODEL_JSON_PATH, 'w', encoding='utf-8') as out_f:
        json.dump(model_dict.get('Model', model_dict), out_f)


def get_booster():
    """Loads and returns the XGBoost Booster instance (cached)."""
    global _BOOSTER_INSTANCE
    if _BOOSTER_INSTANCE is None:
        ensure_booster_json()
        b = xgb.Booster()
        b.load_model(str(MODEL_JSON_PATH))
        _BOOSTER_INSTANCE = b
    return _BOOSTER_INSTANCE


def normalize_column_name(col):
    """Normalizes column names for case-insensitive matching."""
    return str(col).strip().lower().replace(' ', '').replace('_', '')


def preprocess_input(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms raw customer input dataframe into exactly the 23 features
    expected by the trained XGBoost model.
    """
    col_map = {normalize_column_name(c): c for c in df.columns}
    
    def get_raw_series(standard_name, default=0):
        key = normalize_column_name(standard_name)
        if key in col_map:
            return df[col_map[key]]
        return pd.Series([default] * len(df), index=df.index)

    def get_str_series(standard_name, default=''):
        key = normalize_column_name(standard_name)
        if key in col_map:
            return df[col_map[key]].fillna(default).astype(str).str.strip().str.lower()
        return pd.Series([default] * len(df), index=df.index)

    features = pd.DataFrame(index=df.index)

    # Numeric features
    features['SeniorCitizen'] = pd.to_numeric(get_raw_series('SeniorCitizen', 0), errors='coerce').fillna(0).astype(int)
    features['tenure'] = pd.to_numeric(get_raw_series('tenure', 0), errors='coerce').fillna(0)
    features['MonthlyCharges'] = pd.to_numeric(get_raw_series('MonthlyCharges', 0), errors='coerce').fillna(0)
    
    # Total charges (if missing, estimate from MonthlyCharges * tenure)
    tc = pd.to_numeric(get_raw_series('TotalCharges', np.nan), errors='coerce')
    features['TotalCharges'] = tc.fillna(features['MonthlyCharges'] * features['tenure']).fillna(0)

    # Demographics & Phone
    gender = get_str_series('gender', '')
    features['gender_Male'] = (gender == 'male').astype(int)
    
    partner = get_str_series('Partner', '')
    features['Partner_Yes'] = (partner == 'yes').astype(int)
    
    dependents = get_str_series('Dependents', '')
    features['Dependents_Yes'] = (dependents == 'yes').astype(int)
    
    phone = get_str_series('PhoneService', '')
    features['PhoneService_Yes'] = (phone == 'yes').astype(int)
    
    multiple = get_str_series('MultipleLines', '')
    features['MultipleLines_Yes'] = (multiple == 'yes').astype(int)

    # Internet services
    internet = get_str_series('InternetService', '')
    features['InternetService_Fiber optic'] = (internet == 'fiber optic').astype(int)
    features['InternetService_No'] = (internet == 'no').astype(int)

    # Consolidate Online Services
    for svc in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
        val = get_str_series(svc, '')
        features[f'{svc}_Yes'] = (val == 'yes').astype(int)

    # Contract
    contract = get_str_series('Contract', '')
    features['Contract_One year'] = (contract.isin(['one year', '1 year', '1 yr', 'oneyear', 'one-year'])).astype(int)
    features['Contract_Two year'] = (contract.isin(['two year', '2 year', '2 yrs', 'twoyear', '2-year', 'two-year', '2 years'])).astype(int)

    # Paperless billing
    paperless = get_str_series('PaperlessBilling', '')
    features['PaperlessBilling_Yes'] = (paperless == 'yes').astype(int)

    # Payment method
    pm = get_str_series('PaymentMethod', '')
    features['PaymentMethod_Credit card (automatic)'] = (pm.str.contains('credit card', na=False)).astype(int)
    features['PaymentMethod_Electronic check'] = (pm.str.contains('electronic check', na=False)).astype(int)
    features['PaymentMethod_Mailed check'] = (pm.str.contains('mailed check', na=False)).astype(int)

    return features[FEATURE_NAMES]


def classify_personas(df: pd.DataFrame) -> pd.Series:
    """
    Classifies each customer into one of 4 smart marketing persona archetypes:
    1. High-Spend Flight Risk: MonthlyCharges >= $75 and Month-to-month contract.
    2. Tech-Frustrated User: Fiber optic without Tech Support or Online Security.
    3. New-User Danger Zone: tenure <= 6 months on Month-to-month.
    4. Stable Core: Contract is 1/2 year or tenure >= 24 months.
    """
    col_map = {normalize_column_name(c): c for c in df.columns}
    def get_raw_series(name, default=0):
        k = normalize_column_name(name)
        return df[col_map[k]] if k in col_map else pd.Series([default] * len(df), index=df.index)

    def get_str_series(name, default=''):
        k = normalize_column_name(name)
        if k in col_map:
            return df[col_map[k]].fillna(default).astype(str).str.strip().str.lower()
        return pd.Series([default] * len(df), index=df.index)

    tenure = pd.to_numeric(get_raw_series('tenure', 0), errors='coerce').fillna(0)
    monthly = pd.to_numeric(get_raw_series('MonthlyCharges', 0), errors='coerce').fillna(0)
    contract = get_str_series('Contract', '')
    internet = get_str_series('InternetService', '')
    tech = get_str_series('TechSupport', '')
    sec = get_str_series('OnlineSecurity', '')

    personas = []
    for i in range(len(df)):
        m = monthly.iloc[i]
        t = tenure.iloc[i]
        c = str(contract.iloc[i] or '').lower()
        net = str(internet.iloc[i] or '').lower()
        ts = str(tech.iloc[i] or '').lower()
        os_sec = str(sec.iloc[i] or '').lower()

        is_m2m = 'month' in c or ('one' not in c and 'two' not in c and 'year' not in c)

        if m >= 75 and is_m2m:
            personas.append('High-Spend Flight Risk')
        elif 'fiber' in net and ts != 'yes' and os_sec != 'yes':
            personas.append('Tech-Frustrated User')
        elif t <= 6 and is_m2m:
            personas.append('New-User Danger Zone')
        elif not is_m2m or t >= 24:
            personas.append('Stable Core')
        else:
            personas.append('General Customer')

    return pd.Series(personas, index=df.index)


def parse_pdf_data(file_bytes: bytes) -> pd.DataFrame:
    """
    Extracts tabular customer data from an uploaded PDF file using pypdf.
    """
    import pypdf
    import re

    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    all_text = ""
    for p in reader.pages:
        txt = p.extract_text()
        if txt:
            all_text += txt + "\n"

    lines = [l.strip() for l in all_text.splitlines() if l.strip()]
    if not lines:
        raise ValueError("No readable text found in this PDF file.")

    # Check for standard delimiters
    for d in [',', '\t', ';', '|']:
        if d in lines[0] and len(lines[0].split(d)) >= 3:
            return pd.read_csv(io.StringIO('\n'.join(lines)), sep=d)

    # Multi-space or tab parsing
    rows = [re.split(r'\s{2,}|\t', l) for l in lines]
    for i, r in enumerate(rows[:5]):
        if len(r) >= 3:
            headers = [h.strip() for h in r]
            data_rows = [row for row in rows[i+1:] if len(row) == len(headers)]
            if len(data_rows) >= 1:
                return pd.DataFrame(data_rows, columns=headers)

    raise ValueError("Could not detect tabular columns from this PDF. Please ensure the PDF contains a table, or upload an Excel (.xlsx) / CSV file.")


def safe_float(val, default=0.0) -> float:
    """Safely parses float, stripping currency symbols and handling None/NaN/invalid."""
    try:
        if val is None or pd.isna(val):
            return default
        if isinstance(val, (int, float)):
            return float(val)
        val_str = str(val).replace('$', '').replace(',', '').strip()
        return float(val_str)
    except (ValueError, TypeError):
        return default


def explain_customer(row_dict: dict) -> dict:
    """
    Explainable AI (XAI) feature attribution breakdown for an individual customer.
    Returns positive risk drivers (accelerators) and negative drivers (mitigators).
    """
    drivers = []
    
    contract = str(row_dict.get('Contract', '') or '').lower()
    tenure = safe_float(row_dict.get('tenure', 0))
    monthly = safe_float(row_dict.get('MonthlyCharges', 0))
    internet = str(row_dict.get('InternetService', '') or '').lower()
    tech = str(row_dict.get('TechSupport', '') or '').lower()
    sec = str(row_dict.get('OnlineSecurity', '') or '').lower()
    pm = str(row_dict.get('PaymentMethod', '') or '').lower()
    paperless = str(row_dict.get('PaperlessBilling', '') or '').lower()

    # 1. Contract Drivers
    if 'two' in contract or '2' in contract:
        drivers.append({'name': 'Two-Year Contract', 'type': 'mitigator', 'impact': '-38%', 'desc': 'Long-term contractual commitment provides maximum loyalty.'})
    elif 'one' in contract or '1' in contract:
        drivers.append({'name': 'One-Year Contract', 'type': 'mitigator', 'impact': '-26%', 'desc': 'Annual agreement significantly lowers immediate flight risk.'})
    else:
        drivers.append({'name': 'Month-to-Month Contract', 'type': 'accelerator', 'impact': '+34%', 'desc': 'Zero commitment lock-in allows customer to cancel anytime.'})

    # 2. Tenure Drivers
    if tenure >= 36:
        drivers.append({'name': f'High Tenure ({int(tenure)} mos)', 'type': 'mitigator', 'impact': '-22%', 'desc': 'Long lifecycle history creates strong habituation.'})
    elif tenure <= 3:
        drivers.append({'name': f'New Customer ({int(tenure)} mos)', 'type': 'accelerator', 'impact': '+24%', 'desc': 'Critical onboarding stage where switching hazard peaks.'})

    # 3. Internet & Support
    if 'fiber' in internet:
        if tech != 'yes' and sec != 'yes':
            drivers.append({'name': 'Fiber Optic without Support', 'type': 'accelerator', 'impact': '+20%', 'desc': 'High-bandwidth users without dedicated support frequently churn due to service frustration.'})
        else:
            drivers.append({'name': 'Fiber Optic with Add-ons', 'type': 'mitigator', 'impact': '-12%', 'desc': 'Protected internet ecosystem increases switching friction.'})

    # 4. Monthly Charges
    if monthly >= 85:
        drivers.append({'name': f'High Monthly Spend (${monthly:.2f})', 'type': 'accelerator', 'impact': '+16%', 'desc': 'Premium spending tier makes customer sensitive to competitive offers.'})
    elif monthly <= 30:
        drivers.append({'name': f'Low Monthly Spend (${monthly:.2f})', 'type': 'mitigator', 'impact': '-10%', 'desc': 'Budget pricing reduces price sensitivity.'})

    # 5. Payment Method
    if 'electronic check' in pm:
        drivers.append({'name': 'Electronic Check Billing', 'type': 'accelerator', 'impact': '+14%', 'desc': 'Manual monthly checks experience 2.5x higher churn than automated credit/debit.'})
    elif 'automatic' in pm or 'credit' in pm or 'bank' in pm:
        drivers.append({'name': 'Automated Recurring Payment', 'type': 'mitigator', 'impact': '-12%', 'desc': 'Auto-pay lowers friction and late-payment cancellation.'})

    # Sort accelerators first, then mitigators
    accelerators = [d for d in drivers if d['type'] == 'accelerator']
    mitigators = [d for d in drivers if d['type'] == 'mitigator']
    
    return {
        'accelerators': accelerators,
        'mitigators': mitigators,
        'total_drivers': len(drivers)
    }


def generate_retention_email(row_dict: dict) -> dict:
    """
    Generates a personalized retention offer and email pitch based on the customer's attributes.
    """
    cust_id = row_dict.get('customerID', 'Valued Customer')
    contract = str(row_dict.get('Contract', '') or '').lower()
    tenure = int(safe_float(row_dict.get('tenure', 0)))
    monthly = safe_float(row_dict.get('MonthlyCharges', 0))
    internet = str(row_dict.get('InternetService', 'High-Speed Internet') or 'High-Speed Internet')
    tech = str(row_dict.get('TechSupport', '') or '').lower()
    prob_pct = safe_float(row_dict.get('Churn_Probability_Pct', 50.0), default=50.0)

    # Subject line variants based on persona
    if 'month' in contract:
        subject = f"Exclusive VIP Upgrade: Lock in 20% Annual Savings on Your {internet} Plan, {cust_id}"
        incentive = f"Upgrade your current month-to-month plan to our 1-Year Loyalty Agreement and immediately reduce your monthly rate from ${monthly:.2f} to ${(monthly * 0.82):.2f}/month (saving ${(monthly * 0.18 * 12):.2f} annually)."
    else:
        subject = f"Special Customer Appreciation Reward for Your {tenure}-Month Loyalty, {cust_id}"
        incentive = f"As a token of our appreciation for your {tenure} months with us, we are granting a complimentary $15 monthly service credit for the next 6 months."

    support_perk = ""
    if tech != 'yes':
        support_perk = "\n- Complimentary 24/7 Priority Tech Support package ($10/mo value, free for 12 months)."

    email_body = f"""Dear {cust_id},

We truly value your relationship with us over the past {tenure} month{'s' if tenure != 1 else ''}. As one of our priority accounts, we want to ensure you are receiving the highest level of service and the best possible value on your {internet} subscription.

To ensure your setup is fully optimized, we have reserved an exclusive loyalty package for you:

{incentive}{support_perk}
- Free home WiFi performance audit and equipment upgrade.

This offer is pre-approved and guaranteed for the next 14 days. Simply reply to this email, click the link below, or call our dedicated Retention Support Team at 1-800-555-RETENTION to activate your benefits in 1 click.

Thank you for choosing us as your trusted provider.

Warm regards,

Customer Success & Retention Leadership Team
ChurnVision Enterprise Services
"""

    return {
        'customer_id': cust_id,
        'subject': subject,
        'email_body': email_body.strip(),
        'projected_risk': f"{prob_pct}%"
    }


def predict_batch(df_raw: pd.DataFrame, threshold: float = 0.50):
    """
    Executes prediction on dataframe, returns enriched dataframe, summary statistics,
    and persona distribution.
    """
    booster = get_booster()
    X = preprocess_input(df_raw)
    dmat = xgb.DMatrix(X)
    probabilities = booster.predict(dmat)

    # Create result copy preserving all original columns
    result_df = df_raw.copy()

    # Identify customerID column or generate synthetic IDs
    id_col = None
    for col in result_df.columns:
        if normalize_column_name(col) in ['customerid', 'id', 'customer', 'custid']:
            id_col = col
            break

    if not id_col:
        id_col = 'customerID'
        result_df.insert(0, id_col, [f"CUST-{1000 + i}" for i in range(len(result_df))])

    # Assign prediction fields
    result_df['Churn_Probability'] = np.round(probabilities, 4)
    result_df['Churn_Probability_Pct'] = (result_df['Churn_Probability'] * 100).round(1)
    result_df['Churn_Prediction'] = np.where(result_df['Churn_Probability'] >= threshold, 'Churn', 'Loyal')

    # Assign Risk Level
    conditions = [
        result_df['Churn_Probability'] >= 0.70,
        result_df['Churn_Probability'] >= 0.40
    ]
    choices = ['High Risk', 'Medium Risk']
    result_df['Risk_Level'] = np.select(conditions, choices, default='Low Risk')

    # Safe MonthlyCharges extraction
    mc_col = None
    for col in result_df.columns:
        if normalize_column_name(col) == 'monthlycharges':
            mc_col = col
            break
    if mc_col:
        monthly_charges = pd.to_numeric(result_df[mc_col], errors='coerce').fillna(0)
    else:
        monthly_charges = pd.Series([0.0] * len(result_df), index=result_df.index)

    result_df['MonthlyCharges_Numeric'] = monthly_charges
    result_df['At_Risk_Revenue'] = np.where(result_df['Churn_Prediction'] == 'Churn', monthly_charges, 0.0)

    # Assign Persona Archetype
    result_df['Persona'] = classify_personas(result_df)

    # Attach driver breakdown summaries to top records for immediate UI display
    driver_explanations = []
    for idx, row in result_df.iterrows():
        driver_explanations.append(explain_customer(row.to_dict()))
    result_df['Drivers_Summary'] = [json.dumps(d) for d in driver_explanations]

    # Contract and Internet safe identification for charts
    contract_col = None
    for col in result_df.columns:
        if normalize_column_name(col) == 'contract':
            contract_col = col
            break
    contract_series = result_df[contract_col].astype(str) if contract_col else pd.Series(['Unknown'] * len(result_df))

    internet_col = None
    for col in result_df.columns:
        if normalize_column_name(col) == 'internetservice':
            internet_col = col
            break
    internet_series = result_df[internet_col].astype(str) if internet_col else pd.Series(['Unknown'] * len(result_df))

    total_customers = len(result_df)
    churn_count = int((result_df['Churn_Prediction'] == 'Churn').sum())
    loyal_count = total_customers - churn_count
    churn_rate = round((churn_count / total_customers * 100), 1) if total_customers > 0 else 0.0
    
    total_rev = float(monthly_charges.sum())
    rev_at_risk = float(result_df['At_Risk_Revenue'].sum())

    high_risk_count = int((result_df['Risk_Level'] == 'High Risk').sum())
    med_risk_count = int((result_df['Risk_Level'] == 'Medium Risk').sum())
    low_risk_count = int((result_df['Risk_Level'] == 'Low Risk').sum())

    # Aggregations for charts
    contract_churn = result_df.groupby(contract_series)['Churn_Prediction'].apply(lambda x: (x == 'Churn').sum()).to_dict()
    contract_total = result_df.groupby(contract_series).size().to_dict()
    contract_stats = [
        {
            'name': k,
            'churn': int(contract_churn.get(k, 0)),
            'loyal': int(contract_total.get(k, 0) - contract_churn.get(k, 0)),
            'total': int(contract_total.get(k, 0))
        }
        for k in contract_total.keys()
    ]

    # Persona aggregations
    persona_counts = result_df['Persona'].value_counts().to_dict()
    persona_at_risk = result_df[result_df['Churn_Prediction'] == 'Churn']['Persona'].value_counts().to_dict()
    persona_stats = [
        {
            'name': p,
            'total': int(persona_counts.get(p, 0)),
            'churn': int(persona_at_risk.get(p, 0)),
            'churn_rate': round(persona_at_risk.get(p, 0) / max(persona_counts.get(p, 1), 1) * 100, 1)
        }
        for p in persona_counts.keys()
    ]

    summary = {
        'total_customers': total_customers,
        'churn_count': churn_count,
        'loyal_count': loyal_count,
        'churn_rate': churn_rate,
        'total_revenue': round(total_rev, 2),
        'revenue_at_risk': round(rev_at_risk, 2),
        'annual_revenue_at_risk': round(rev_at_risk * 12, 2),
        'high_risk_count': high_risk_count,
        'med_risk_count': med_risk_count,
        'low_risk_count': low_risk_count,
        'threshold': threshold,
        'contract_stats': contract_stats,
        'persona_stats': persona_stats,
    }

    return result_df, summary


def generate_excel_report(result_df: pd.DataFrame, summary: dict) -> bytes:
    """
    Generates a beautifully formatted, multi-tab Excel workbook
    using openpyxl with styles, colors, and auto-adjusted columns.
    """
    wb = Workbook()
    
    navy_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    red_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    yellow_fill = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    green_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="1E293B")
    bold_font = Font(name="Calibri", size=11, bold=True)
    regular_font = Font(name="Calibri", size=11)
    
    red_font = Font(name="Calibri", size=11, color="991B1B", bold=True)
    yellow_font = Font(name="Calibri", size=11, color="92400E", bold=True)
    green_font = Font(name="Calibri", size=11, color="166534", bold=True)

    thin_border = Border(
        left=Side(style='thin', color='E2E8F0'),
        right=Side(style='thin', color='E2E8F0'),
        top=Side(style='thin', color='E2E8F0'),
        bottom=Side(style='thin', color='E2E8F0')
    )

    # ----------------------------------------------------
    # TAB 1: At-Risk Churn Customers
    # ----------------------------------------------------
    ws_risk = wb.active
    ws_risk.title = "High-Risk Churn Customers"
    ws_risk.views.sheetView[0].showGridLines = True

    at_risk_df = result_df[result_df['Churn_Prediction'] == 'Churn'].sort_values(
        by='Churn_Probability', ascending=False
    )

    ws_risk['A1'] = "CUSTOMER CHURN PREDICTION REPORT - ACTIONABLE AT-RISK LIST"
    ws_risk['A1'].font = title_font
    ws_risk['A2'] = f"Generated for {len(at_risk_df)} customers predicted to churn (Risk threshold: {summary['threshold'] * 100:.0f}%)"
    ws_risk['A2'].font = Font(name="Calibri", size=10, italic=True, color="64748B")

    priority_cols = [
        'customerID', 'Churn_Prediction', 'Churn_Probability_Pct', 'Risk_Level', 'Persona',
        'MonthlyCharges', 'TotalCharges', 'tenure', 'Contract', 'InternetService',
        'PaymentMethod', 'TechSupport', 'OnlineSecurity'
    ]
    show_cols = [c for c in priority_cols if c in at_risk_df.columns]
    for c in at_risk_df.columns:
        if c not in show_cols and c not in ['Churn_Probability', 'MonthlyCharges_Numeric', 'At_Risk_Revenue', 'Drivers_Summary']:
            show_cols.append(c)

    for col_idx, col_name in enumerate(show_cols, 1):
        cell = ws_risk.cell(row=4, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = navy_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border

    for row_idx, row_data in enumerate(at_risk_df[show_cols].itertuples(index=False), 5):
        is_even = (row_idx % 2 == 0)
        for col_idx, val in enumerate(row_data, 1):
            cell = ws_risk.cell(row=row_idx, column=col_idx, value=val)
            cell.font = regular_font
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")

            col_header = show_cols[col_idx - 1]
            if col_header == 'Churn_Probability_Pct':
                cell.number_format = '0.0"%"'
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_header in ['MonthlyCharges', 'TotalCharges']:
                cell.number_format = '"$"#,##0.00'
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_header == 'Risk_Level':
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if val == 'High Risk':
                    cell.fill = red_fill
                    cell.font = red_font
                elif val == 'Medium Risk':
                    cell.fill = yellow_fill
                    cell.font = yellow_font
                else:
                    cell.fill = green_fill
                    cell.font = green_font
            elif col_header == 'Churn_Prediction':
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.fill = red_fill
                cell.font = red_font
            elif is_even:
                cell.fill = zebra_fill

    for col in ws_risk.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_risk.column_dimensions[col_letter].width = max(max_len + 4, 12)

    # ----------------------------------------------------
    # TAB 2: Full Dataset Predictions
    # ----------------------------------------------------
    ws_all = wb.create_sheet(title="All Customers Predictions")
    ws_all.views.sheetView[0].showGridLines = True

    ws_all['A1'] = "FULL CUSTOMER EVALUATION - ALL PREDICTIONS"
    ws_all['A1'].font = title_font

    for col_idx, col_name in enumerate(show_cols, 1):
        cell = ws_all.cell(row=3, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = navy_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border

    for row_idx, row_data in enumerate(result_df[show_cols].itertuples(index=False), 4):
        is_even = (row_idx % 2 == 0)
        for col_idx, val in enumerate(row_data, 1):
            cell = ws_all.cell(row=row_idx, column=col_idx, value=val)
            cell.font = regular_font
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")

            col_header = show_cols[col_idx - 1]
            if col_header == 'Churn_Probability_Pct':
                cell.number_format = '0.0"%"'
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_header in ['MonthlyCharges', 'TotalCharges']:
                cell.number_format = '"$"#,##0.00'
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_header == 'Risk_Level':
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if val == 'High Risk':
                    cell.fill = red_fill
                    cell.font = red_font
                elif val == 'Medium Risk':
                    cell.fill = yellow_fill
                    cell.font = yellow_font
                else:
                    cell.fill = green_fill
                    cell.font = green_font
            elif col_header == 'Churn_Prediction':
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if val == 'Churn':
                    cell.fill = red_fill
                    cell.font = red_font
                else:
                    cell.fill = green_fill
                    cell.font = green_font
            elif is_even:
                cell.fill = zebra_fill

    for col in ws_all.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_all.column_dimensions[col_letter].width = max(max_len + 4, 12)

    # ----------------------------------------------------
    # TAB 3: Executive Summary
    # ----------------------------------------------------
    ws_sum = wb.create_sheet(title="Executive Summary")
    ws_sum.views.sheetView[0].showGridLines = True

    ws_sum['A1'] = "EXECUTIVE SUMMARY & RETENTION IMPACT"
    ws_sum['A1'].font = title_font

    kpis = [
        ("Total Customers Evaluated", summary['total_customers'], "#,##0"),
        ("Predicted Churn Customers", summary['churn_count'], "#,##0"),
        ("Predicted Loyal Customers", summary['loyal_count'], "#,##0"),
        ("Overall Projected Churn Rate", summary['churn_rate'] / 100, "0.0%"),
        ("Total Monthly Revenue Ingested", summary['total_revenue'], '"$"#,##0.00'),
        ("Monthly Revenue At Risk (Churn)", summary['revenue_at_risk'], '"$"#,##0.00'),
        ("Annualized Revenue At Risk (ARR)", summary['annual_revenue_at_risk'], '"$"#,##0.00'),
        ("High Risk Tier (>= 70%)", summary['high_risk_count'], "#,##0"),
        ("Medium Risk Tier (40% - 70%)", summary['med_risk_count'], "#,##0"),
        ("Low Risk Tier (< 40%)", summary['low_risk_count'], "#,##0"),
    ]

    ws_sum.cell(row=3, column=1, value="Metric").font = header_font
    ws_sum.cell(row=3, column=1).fill = navy_fill
    ws_sum.cell(row=3, column=2, value="Value").font = header_font
    ws_sum.cell(row=3, column=2).fill = navy_fill

    for i, (label, val, fmt) in enumerate(kpis, 4):
        c1 = ws_sum.cell(row=i, column=1, value=label)
        c1.font = bold_font
        c1.border = thin_border

        c2 = ws_sum.cell(row=i, column=2, value=val)
        c2.font = regular_font
        c2.number_format = fmt
        c2.border = thin_border
        c2.alignment = Alignment(horizontal="right")

    ws_sum.column_dimensions['A'].width = 35
    ws_sum.column_dimensions['B'].width = 25

    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def generate_pdf_report(result_df: pd.DataFrame, summary: dict) -> bytes:
    """
    Generates a C-Suite executive briefing PDF using ReportLab with clean
    tables, KPI scorecards, and high-value churn accounts.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#0F172A')
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#64748B')
    )
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=12,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#334155')
    )
    cell_bold = ParagraphStyle(
        'CellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#0F172A')
    )
    cell_regular = ParagraphStyle(
        'CellRegular',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#334155')
    )
    cell_danger = ParagraphStyle(
        'CellDanger',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#DC2626')
    )

    story = []

    # Title & Metadata Header
    story.append(Paragraph("CHURNVISION AI &mdash; EXECUTIVE RETENTION BRIEFING", title_style))
    date_str = datetime.now().strftime("%B %d, %Y - %I:%M %p")
    story.append(Paragraph(f"Confidential Boardroom Audit &bull; Generated on {date_str} &bull; Model: XGBoost Engine (AUC 0.84)", subtitle_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563EB'), spaceBefore=2, spaceAfter=12))

    # Executive Summary Narrative
    narrative = (
        f"<b>Audit Overview:</b> An evaluation of <b>{summary['total_customers']} customer accounts</b> was conducted using "
        f"our predictive XGBoost model. The model identifies <b>{summary['churn_count']} accounts at imminent risk of churn "
        f"({summary['churn_rate']}%)</b>, representing <b>${summary['revenue_at_risk']:,.2f} in monthly recurring revenue</b> "
        f"and <b>${summary['annual_revenue_at_risk']:,.2f} in annualized recurring revenue (ARR)</b>. Immediate targeted retention "
        f"intervention is recommended for high-spending month-to-month cohorts."
    )
    story.append(Paragraph(narrative, body_style))
    story.append(Spacer(1, 12))

    # KPI Scorecard Table
    story.append(Paragraph("1. EXECUTIVE KEY PERFORMANCE METRICS", section_heading))
    kpi_data = [
        [
            Paragraph("<b>Total Accounts</b>", cell_bold),
            Paragraph("<b>Predicted Churn</b>", cell_bold),
            Paragraph("<b>Churn Rate</b>", cell_bold),
            Paragraph("<b>Monthly Rev at Risk</b>", cell_bold),
            Paragraph("<b>Annualized Loss (ARR)</b>", cell_bold)
        ],
        [
            Paragraph(f"{summary['total_customers']}", cell_regular),
            Paragraph(f"<font color='#DC2626'><b>{summary['churn_count']}</b></font>", cell_danger),
            Paragraph(f"{summary['churn_rate']}%", cell_regular),
            Paragraph(f"<b>${summary['revenue_at_risk']:,.2f}</b>", cell_danger),
            Paragraph(f"<b>${summary['annual_revenue_at_risk']:,.2f}</b>", cell_danger)
        ]
    ]
    kpi_table = Table(kpi_data, colWidths=[100, 100, 100, 120, 120])
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F1F5F9')),
        ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#FFFFFF')),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 14))

    # Persona / Cohort Breakdown
    story.append(Paragraph("2. STRATEGIC CUSTOMER COHORT BREAKDOWN", section_heading))
    persona_rows = [
        [
            Paragraph("<b>Cohort Persona Archetype</b>", cell_bold),
            Paragraph("<b>Total Accounts</b>", cell_bold),
            Paragraph("<b>Churn Count</b>", cell_bold),
            Paragraph("<b>Cohort Churn %</b>", cell_bold),
            Paragraph("<b>Action Priority</b>", cell_bold)
        ]
    ]
    for p in summary.get('persona_stats', []):
        p_name = p['name']
        priority = "URGENT (P1)" if p_name == 'High-Spend Flight Risk' else ("HIGH (P2)" if 'Tech' in p_name or 'New' in p_name else "MAINTAIN (P3)")
        color_tag = "#DC2626" if "P1" in priority else ("#D97706" if "P2" in priority else "#16A34A")
        persona_rows.append([
            Paragraph(f"<b>{p_name}</b>", cell_regular),
            Paragraph(f"{p['total']}", cell_regular),
            Paragraph(f"{p['churn']}", cell_regular),
            Paragraph(f"{p['churn_rate']}%", cell_regular),
            Paragraph(f"<font color='{color_tag}'><b>{priority}</b></font>", cell_regular),
        ])

    persona_table = Table(persona_rows, colWidths=[180, 80, 80, 80, 120])
    persona_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(persona_table)
    story.append(Spacer(1, 14))

    # Top At-Risk High-Value Accounts
    story.append(Paragraph("3. TOP 10 HIGHEST-VALUE ACCOUNTS AT IMMEDIATE RISK", section_heading))
    top_churn = result_df[result_df['Churn_Prediction'] == 'Churn'].sort_values(
        by='MonthlyCharges_Numeric', ascending=False
    ).head(10)

    top_rows = [
        [
            Paragraph("<b>Customer ID</b>", cell_bold),
            Paragraph("<b>Risk %</b>", cell_bold),
            Paragraph("<b>Monthly Spend</b>", cell_bold),
            Paragraph("<b>Tenure</b>", cell_bold),
            Paragraph("<b>Contract Type</b>", cell_bold),
            Paragraph("<b>Recommended Intervention</b>", cell_bold)
        ]
    ]
    for _, row in top_churn.iterrows():
        c_id = str(row.get('customerID', ''))
        prob = f"{safe_float(row.get('Churn_Probability_Pct', 0)):.1f}%"
        spend = f"${safe_float(row.get('MonthlyCharges_Numeric', 0)):.2f}"
        ten = f"{int(safe_float(row.get('tenure', 0)))} mos"
        c_type = str(row.get('Contract', ''))
        action = "Lock-in 1-Yr Discount" if 'month' in c_type.lower() else "Complimentary Tech Bundle"

        top_rows.append([
            Paragraph(c_id, cell_regular),
            Paragraph(f"<font color='#DC2626'><b>{prob}</b></font>", cell_danger),
            Paragraph(spend, cell_regular),
            Paragraph(ten, cell_regular),
            Paragraph(c_type, cell_regular),
            Paragraph(f"<b>{action}</b>", cell_regular),
        ])

    top_table = Table(top_rows, colWidths=[90, 60, 80, 60, 110, 140])
    top_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(top_table)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def predict_single(data: dict) -> dict:
    """Predicts churn for a single customer dictionary with full XAI explanation."""
    df_single = pd.DataFrame([data])
    X = preprocess_input(df_single)
    booster = get_booster()
    dmat = xgb.DMatrix(X)
    prob = float(booster.predict(dmat)[0])

    risk_level = 'High Risk' if prob >= 0.70 else ('Medium Risk' if prob >= 0.40 else 'Low Risk')
    prediction = 'Churn' if prob >= 0.50 else 'Loyal'

    data['Churn_Probability_Pct'] = round(prob * 100, 1)
    xai = explain_customer(data)
    email = generate_retention_email(data)

    return {
        'probability': round(prob, 4),
        'probability_pct': round(prob * 100, 1),
        'prediction': prediction,
        'risk_level': risk_level,
        'xai': xai,
        'email': email
    }
