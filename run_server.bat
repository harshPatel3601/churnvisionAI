@echo off
title ChurnVision AI - Churn Prediction Engine
echo =====================================================================
echo  Starting ChurnVision AI - Django Churn Prediction Web Application
echo =====================================================================
echo.
echo  Access the web interface at: http://127.0.0.1:8000/
echo  Press Ctrl+C to stop the server.
echo.
python manage.py runserver 127.0.0.1:8000
pause
