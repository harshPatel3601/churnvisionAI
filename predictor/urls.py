from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard_view, name='dashboard'),
    path('export-excel/', views.export_excel_view, name='export_excel'),
    path('export-pdf/', views.export_pdf_view, name='export_pdf'),
    path('download-sample/', views.download_sample_view, name='download_sample'),
    path('simulator/', views.simulator_view, name='simulator'),
    path('clear-session/', views.clear_session_view, name='clear_session'),
    path('api/predict-single/', views.api_predict_single, name='api_predict_single'),
    path('api/customer-details/<str:cust_id>/', views.api_customer_details, name='api_customer_details'),
]
