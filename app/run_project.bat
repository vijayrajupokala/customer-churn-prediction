
@echo off
title Customer Churn Prediction

cd /d "%~dp0"

echo Starting Customer Churn Prediction Project...

call venv\Scripts\activate

python -m uvicorn app.main:app --reload

pause
