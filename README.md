# 🏠 House Price Prediction

A machine learning web app that estimates California house prices with Linear Regression, built with Python, Scikit-learn and Streamlit.

## Features
- Dark dashboard with sidebar navigation
- House input form with validation and a Predict button
- KPI cards: algorithm, R², MAE, RMSE
- Charts: price distribution, correlation heatmap, actual vs predicted, model performance
- Session prediction history, reset button, About page

## Model results (test set)
| Metric | Value |
|---|---|
| MAE | 50,670.74 |
| MSE | 4,908,476,721.16 |
| RMSE | 70,060.52 |
| R² | 0.6254 |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model
```bash
pip install kagglehub
python data_analysis.py
```
This saves `house_price_model.pkl`, `metrics.json`, `cleaned_housing.csv` and `test_predictions.csv`.

## Project files
| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `model_utils.py` | Prediction/validation helper functions |
| `data_analysis.py` | EDA, training, evaluation, saves the model and data files |
| `dataset.py` | Downloads the dataset with KaggleHub |
