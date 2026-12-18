# LOW-PAID WORKERS — Data Analytics System

A Python and Streamlit application styled to match the previous PHP Data Analytics System.

## Built-in dataset
`wage_workers.csv` is bundled with the project. No manual upload is required.
The application reshapes the 2001–2018 columns into 486 observations (9 categories × 3 indicators × 18 years).

## Run on Windows
```cmd
cd low_paid_workers_streamlit
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open the Local URL shown by Streamlit (normally http://localhost:8501).

## Navigation
Dashboard, Data Visualization, Descriptive Analytics, Predictive Analytics,
Model Evaluation, Model Comparison, and Data Explorer.

## Classification target
For each indicator, records are labeled Above Median or At or Below Median.
Predictors are Category, Indicator, and Year. Recorded Value is not used as a predictor.
