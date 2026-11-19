import io
import json
from pathlib import Path
import pandas as pd
from django.shortcuts import render, redirect
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib import messages
from .services import (
    predict_batch,
    generate_excel_report,
    generate_pdf_report,
    predict_single,
    explain_customer,
    generate_retention_email,
    SAMPLE_EXCEL_PATH
)

SESSION_KEY_DATA = 'churn_prediction_data'
SESSION_KEY_SUMMARY = 'churn_prediction_summary'
SESSION_KEY_RAW_DATA = 'churn_raw_data'
SESSION_KEY_FILENAME = 'churn_filename'


def make_dashboard_config(has_results: bool, summary: dict = None) -> str:
    """Builds a clean, safe JSON configuration for frontend JavaScript."""
    if not has_results or not summary:
        return json.dumps({'hasResults': False})
    return json.dumps({
        'hasResults': True,
        'churnCount': int(summary.get('churn_count', 0)),
        'loyalCount': int(summary.get('loyal_count', 0)),
        'totalRevAtRisk': float(summary.get('revenue_at_risk', 0.0)),
        'highRisk': int(summary.get('high_risk_count', 0)),
        'medRisk': int(summary.get('med_risk_count', 0)),
        'lowRisk': int(summary.get('low_risk_count', 0)),
        'contractStats': summary.get('contract_stats', [])
    })


def dashboard_view(request):
    """
    Main dashboard for file ingestion, analytics, persona clusters,
    financial ROI modeler, and churn prediction.
    """
    context = {
        'has_results': False,
        'summary': None,
        'results_json': '[]',
        'threshold': 0.50,
        'table_rows': [],
        'dashboard_config_json': json.dumps({'hasResults': False})
    }

    try:
        threshold = float(request.GET.get('threshold', request.POST.get('threshold', 0.50)))
    except (ValueError, TypeError):
        threshold = 0.50

    context['threshold'] = threshold

    # 1. New file uploaded via POST
    if request.method == 'POST' and 'customer_file' in request.FILES:
        uploaded_file = request.FILES['customer_file']
        filename = uploaded_file.name.lower()

        try:
            if filename.endswith(('.xlsx', '.xls')):
                df_raw = pd.read_excel(uploaded_file)
            elif filename.endswith('.csv'):
                df_raw = pd.read_csv(uploaded_file)
            elif filename.endswith('.pdf'):
                from .services import parse_pdf_data
                df_raw = parse_pdf_data(uploaded_file.read())
            else:
                messages.error(request, "Invalid file format. Please upload an Excel (.xlsx, .xls), CSV (.csv), or PDF (.pdf) file.")
                return render(request, 'predictor/dashboard.html', context)

            if df_raw.empty:
                messages.error(request, "Uploaded file contains no data.")
                return render(request, 'predictor/dashboard.html', context)

            result_df, summary = predict_batch(df_raw, threshold=threshold)

            # Store serialized data into session for Excel & PDF export and threshold tuning
            request.session[SESSION_KEY_DATA] = result_df.to_json(orient='records')
            request.session[SESSION_KEY_SUMMARY] = summary
            request.session[SESSION_KEY_RAW_DATA] = df_raw.to_json(orient='records')
            request.session[SESSION_KEY_FILENAME] = uploaded_file.name

            # Prepare data for template rendering
            records = result_df.to_dict(orient='records')
            context.update({
                'has_results': True,
                'summary': summary,
                'contract_stats_json': json.dumps(summary.get('contract_stats', [])),
                'dashboard_config_json': make_dashboard_config(True, summary),
                'results_json': json.dumps(records),
                'table_rows': records[:150],
                'total_table_rows': len(records),
                'filename': uploaded_file.name,
            })
            messages.success(request, f"Successfully analyzed {summary['total_customers']} accounts from {uploaded_file.name}!")

        except Exception as e:
            messages.error(request, f"Error processing file: {str(e)}")
            return render(request, 'predictor/dashboard.html', context)

    # 2. Threshold re-tuned on existing uploaded dataset
    elif request.method == 'POST' and SESSION_KEY_RAW_DATA in request.session:
        try:
            raw_json = request.session.get(SESSION_KEY_RAW_DATA)
            filename = request.session.get(SESSION_KEY_FILENAME, 'Uploaded Data')
            df_raw = pd.read_json(io.StringIO(raw_json), orient='records')

            result_df, summary = predict_batch(df_raw, threshold=threshold)

            request.session[SESSION_KEY_DATA] = result_df.to_json(orient='records')
            request.session[SESSION_KEY_SUMMARY] = summary

            records = result_df.to_dict(orient='records')
            context.update({
                'has_results': True,
                'summary': summary,
                'contract_stats_json': json.dumps(summary.get('contract_stats', [])),
                'dashboard_config_json': make_dashboard_config(True, summary),
                'results_json': json.dumps(records),
                'table_rows': records[:150],
                'total_table_rows': len(records),
                'filename': filename,
            })
            messages.success(request, f"Recalculated predictions at decision threshold {threshold:.2f} ({int(round(threshold * 100))}%). Predicted Churn: {summary['churn_count']} accounts.")
        except Exception as e:
            messages.error(request, f"Error updating threshold: {str(e)}")
            return render(request, 'predictor/dashboard.html', context)

    # 3. Explicit view of stored session results on GET
    elif request.method == 'GET' and request.GET.get('view') == 'results' and SESSION_KEY_DATA in request.session:
        data_json = request.session.get(SESSION_KEY_DATA)
        summary = request.session.get(SESSION_KEY_SUMMARY)
        filename = request.session.get(SESSION_KEY_FILENAME, 'Uploaded Data')
        if data_json and summary:
            records = json.loads(data_json)
            context.update({
                'has_results': True,
                'summary': summary,
                'contract_stats_json': json.dumps(summary.get('contract_stats', [])),
                'dashboard_config_json': make_dashboard_config(True, summary),
                'results_json': data_json,
                'table_rows': records[:150],
                'total_table_rows': len(records),
                'filename': filename,
            })

    return render(request, 'predictor/dashboard.html', context)


def export_excel_view(request):
    """
    Downloads the high-quality styled multi-sheet Excel file of predictions.
    """
    data_json = request.session.get(SESSION_KEY_DATA)
    summary = request.session.get(SESSION_KEY_SUMMARY)

    if not data_json or not summary:
        messages.warning(request, "No active prediction dataset found to export. Please upload a file first.")
        return redirect('dashboard')

    df_results = pd.read_json(io.StringIO(data_json), orient='records')
    excel_bytes = generate_excel_report(df_results, summary)

    response = HttpResponse(
        excel_bytes,
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
    response['Content-Disposition'] = 'attachment; filename="Customer_Churn_Predictions_Report.xlsx"'
    return response


def export_pdf_view(request):
    """
    Downloads the C-suite Executive Briefing PDF report generated with ReportLab.
    """
    data_json = request.session.get(SESSION_KEY_DATA)
    summary = request.session.get(SESSION_KEY_SUMMARY)

    if not data_json or not summary:
        messages.warning(request, "No active prediction dataset found to export. Please upload a file first.")
        return redirect('dashboard')

    df_results = pd.read_json(io.StringIO(data_json), orient='records')
    pdf_bytes = generate_pdf_report(df_results, summary)

    response = HttpResponse(pdf_bytes, content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="ChurnVision_Executive_Briefing.pdf"'
    return response


def api_customer_details(request, cust_id):
    """
    API endpoint returning individual customer's XAI drivers, persona,
    and personalized AI retention email pitch.
    """
    data_json = request.session.get(SESSION_KEY_DATA)
    if not data_json:
        return JsonResponse({'success': False, 'error': 'No active session data'}, status=404)

    try:
        df = pd.read_json(io.StringIO(data_json), orient='records')
        match = df[df['customerID'].astype(str) == str(cust_id)]
        if match.empty:
            return JsonResponse({'success': False, 'error': 'Customer not found'}, status=404)

        raw_row = match.iloc[0].to_dict()
        row = {k: (None if pd.isna(v) else v) for k, v in raw_row.items()}
        xai = explain_customer(row)
        email = generate_retention_email(row)

        return JsonResponse({
            'success': True,
            'customer_id': str(cust_id),
            'customer_data': row,
            'xai': xai,
            'email': email
        })
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


def download_sample_view(request):
    """
    Allows user to download the sample Excel file.
    """
    if not SAMPLE_EXCEL_PATH.exists():
        messages.error(request, "Sample Excel file not found.")
        return redirect('dashboard')

    with open(SAMPLE_EXCEL_PATH, 'rb') as f:
        file_data = f.read()

    response = HttpResponse(
        file_data,
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
    response['Content-Disposition'] = 'attachment; filename="Sample_Telco_Customers.xlsx"'
    return response


def simulator_view(request):
    """
    Interactive single-customer what-if simulation tool.
    """
    prediction_result = None
    initial_data = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 3,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 85.00,
        'TotalCharges': 255.00
    }

    if request.method == 'POST':
        form_data = {
            'gender': request.POST.get('gender', 'Male'),
            'SeniorCitizen': int(request.POST.get('SeniorCitizen', 0)),
            'Partner': request.POST.get('Partner', 'No'),
            'Dependents': request.POST.get('Dependents', 'No'),
            'tenure': float(request.POST.get('tenure', 1)),
            'PhoneService': request.POST.get('PhoneService', 'Yes'),
            'MultipleLines': request.POST.get('MultipleLines', 'No'),
            'InternetService': request.POST.get('InternetService', 'DSL'),
            'OnlineSecurity': request.POST.get('OnlineSecurity', 'No'),
            'OnlineBackup': request.POST.get('OnlineBackup', 'No'),
            'DeviceProtection': request.POST.get('DeviceProtection', 'No'),
            'TechSupport': request.POST.get('TechSupport', 'No'),
            'StreamingTV': request.POST.get('StreamingTV', 'No'),
            'StreamingMovies': request.POST.get('StreamingMovies', 'No'),
            'Contract': request.POST.get('Contract', 'Month-to-month'),
            'PaperlessBilling': request.POST.get('PaperlessBilling', 'Yes'),
            'PaymentMethod': request.POST.get('PaymentMethod', 'Electronic check'),
            'MonthlyCharges': float(request.POST.get('MonthlyCharges', 50.0)),
            'TotalCharges': float(request.POST.get('TotalCharges', 50.0))
        }
        initial_data = form_data
        prediction_result = predict_single(form_data)

    return render(request, 'predictor/simulator.html', {
        'form_data': initial_data,
        'prediction': prediction_result
    })


@csrf_exempt
def api_predict_single(request):
    """
    JSON API for real-time live updates in the simulator.
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST method required'}, status=405)

    try:
        data = json.loads(request.body.decode('utf-8'))
        result = predict_single(data)
        return JsonResponse({'success': True, 'result': result})
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=400)


def clear_session_view(request):
    """Clears uploaded session data."""
    for key in [SESSION_KEY_DATA, SESSION_KEY_SUMMARY, SESSION_KEY_RAW_DATA, SESSION_KEY_FILENAME]:
        if key in request.session:
            del request.session[key]
    messages.info(request, "Dashboard reset. Ready for a new file upload.")
    return redirect('dashboard')
