@echo off
REM Quick start script for Product Review Sentiment Classifier (Windows)

echo ==========================================
echo Product Review Sentiment Classifier
echo ==========================================
echo.

REM Step 1: Setup
echo Step 1: Setting up environment...
python setup.py
echo.

REM Step 2: Download dataset
echo Step 2: Preparing dataset...
python download_dataset.py
echo.

REM Step 3: Train models
echo Step 3: Training models...
python train_models.py
echo.

REM Step 4: Evaluate models (optional)
set /p generate_viz="Do you want to generate visualizations? (y/n): "
if /i "%generate_viz%"=="y" (
    echo Step 4: Generating visualizations...
    python evaluate_models.py
    echo.
)

REM Step 5: Run web app
echo Step 5: Starting web application...
echo The application will be available at http://localhost:5000
echo Press Ctrl+C to stop the server
echo.
python app.py

