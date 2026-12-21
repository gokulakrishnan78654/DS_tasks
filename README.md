# Fremont Bridge Bicycle Traffic Analysis & Forecasting

A Data Science project focused on analyzing bicycle traffic patterns and forecasting future bicycle counts using Exploratory Data Analysis (EDA), statistical time-series models, and deep learning.

## Project Overview

This project uses the Fremont Bridge Bicycle Counter dataset to understand historical bicycle traffic patterns and develop forecasting models for predicting daily bicycle counts.

The project is divided into two major tasks:

- **Task 1 – Exploratory Data Analysis (EDA):** Analyze historical bicycle traffic, identify trends, patterns, seasonality, and key insights.
- **Task 2 – Time Series Forecasting:** Develop and evaluate Seasonal Naive, SARIMA, and LSTM forecasting models to predict daily bicycle traffic.

## Dataset

**Dataset:** Fremont Bridge Bicycle Counter

**Source:** [Seattle Open Data – Fremont Bridge Bicycle Counter](https://data.seattle.gov/Transportation/Fremont-Bridge-Bicycle-Counter/65db-xm6k)

**Analysis Period:** January 2023 – November 2026

**Original Features:**
- Date
- Total Bicycle Count
- West Sidewalk Count
- East Sidewalk Count

The hourly bicycle counts were aggregated into daily totals for forecasting.

## Task 1 – Exploratory Data Analysis

### Objectives

- Understand historical bicycle traffic patterns.
- Analyze daily, weekly, monthly, and yearly trends.
- Identify peak and low traffic periods.
- Explore hourly traffic distribution.
- Generate meaningful visualizations and statistical summaries.

### Key Analysis

1. Data loading and preprocessing.
2. Missing-value identification and handling.
3. Date-time conversion and chronological sorting.
4. Daily bicycle traffic analysis.
5. Weekday traffic pattern analysis.
6. Hourly traffic distribution.
7. Monthly and yearly trend analysis.
8. Identification of peak traffic days.

### Key Findings

- Tuesday recorded the highest average daily bicycle traffic among weekdays.
- Sunday recorded the lowest average daily bicycle traffic.
- The evening peak occurred around 5 PM.
- July showed the highest average monthly bicycle traffic.
- December showed the lowest average monthly bicycle traffic.

### Tools and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Task 2 – Time Series Forecasting

### Objectives

- Prepare daily time-series data.
- Analyze stationarity and seasonality.
- Develop statistical and deep learning forecasting models.
- Compare model performance using evaluation metrics.
- Generate a seven-day bicycle traffic forecast.

### Data Preparation

- Analysis period: January 2023 – November 2026.
- Total calendar records: 1,430.
- Valid daily observations after excluding incomplete days: 1,425.
- Training observations: 1,423.
- Testing observations: 7 days (November 24–30, 2026).

### Stationarity Analysis

The Augmented Dickey-Fuller (ADF) test was used to evaluate stationarity.

| Series | ADF p-value | Interpretation |
|---|---:|---|
| Original series | 0.16868 | Non-stationary at 5% |
| Weekly differenced series (lag 7) | 3.787 × 10⁻¹² | Stationary at 5% |

### Forecasting Models

**1. Seasonal Naive**

Uses the previous week's corresponding weekday bicycle count as the forecast.

**2. SARIMA**

Seasonal Autoregressive Integrated Moving Average model.

- Order: (1, 0, 1)
- Seasonal Order: (1, 1, 1, 7)

**3. LSTM**

Long Short-Term Memory neural network for learning temporal patterns in sequential data.

- Input sequence: 7 days
- LSTM layers: 64 and 32 units
- Dropout: 0.2
- Dense layers for prediction
- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)
- Early stopping used during training.

### Model Evaluation

The models were evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE).

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| LSTM | **920.50** | **1072.16** | **80.65%** |
| Seasonal Naive | 1190.29 | 1620.19 | 103.74% |
| SARIMA | 1226.17 | 1474.97 | 108.42% |

**Best-performing model: LSTM**

LSTM achieved the lowest error values across all three evaluation metrics on the seven-day test period.

### Seven-Day Forecast

The selected LSTM model generated the following forecasts using historical data available through November 30, 2026.

| Date | Predicted Bicycle Count |
|---|---:|
| December 1, 2026 | 1,667 |
| December 2, 2026 | 1,364 |
| December 3, 2026 | 1,157 |
| December 4, 2026 | 1,183 |
| December 5, 2026 | 1,312 |
| December 6, 2026 | 1,301 |
| December 7, 2026 | 1,395 |

### Evaluation Metrics

- **MAE:** Measures the average absolute difference between actual and predicted values.
- **RMSE:** Measures prediction error while penalizing larger errors more heavily.
- **MAPE:** Measures average absolute percentage prediction error.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Statistical Analysis | Statsmodels |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow / Keras |
| Development Environment | Visual Studio Code |
| Version Control | Git and GitHub |

## Project Structure

```text
Fremont-Bicycle-Traffic-Analysis/
│
├── README.md
├── .gitignore
├── data/
├── task1_eda/
│   └── charts/
├── task2_forecasting/
│   ├── task2_step4_6.py
│   ├── task2_step7_lstm.py
│   ├── task2_final_comparison.py
│   ├── charts/
│   └── results/
└── reports/
```

*The structure above is a recommended organization. Update the paths to match the actual repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Fremont-Bicycle-Traffic-Analysis.git
```

### 2. Navigate to the Project

```bash
cd Fremont-Bicycle-Traffic-Analysis
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels tensorflow
```

### 4. Run the Analysis

Run the Task 1 EDA scripts to generate the statistical analysis and visualizations.

Run the Task 2 forecasting scripts in their required order to preprocess the data, train the models, evaluate performance, and generate forecasts.

Example:

```bash
python task2_step7_lstm.py
python task2_final_comparison.py
```

Ensure the required input CSV files are available in the expected locations before running the scripts.

## Results and Deliverables

The project produces:

- Exploratory data analysis visualizations.
- Daily, weekly, monthly, and yearly traffic summaries.
- Stationarity test results.
- Model training and evaluation outputs.
- Actual versus predicted comparison charts.
- MAE, RMSE, and MAPE comparison charts.
- Seven-day forecasting results.
- Technical documentation.

## Limitations and Future Improvements

- The forecasting evaluation uses a seven-day test period, which is limited for assessing long-term generalization.
- The relatively high MAPE indicates considerable prediction uncertainty.
- SARIMA reported a convergence warning during final model fitting.
- Future improvements include rolling-origin cross-validation, hyperparameter tuning, additional external features such as weather and holidays, and comparison with additional forecasting models.

## Conclusion

This project demonstrates an end-to-end data science workflow, from data preprocessing and exploratory analysis to statistical forecasting and deep learning.

Among the three evaluated forecasting models, LSTM achieved the lowest MAE, RMSE, and MAPE on the selected test period. The project highlights how time-series analysis and deep learning can be applied to understand and forecast urban bicycle traffic.

---

**Project Domain:** Data Science | Time Series Analysis | Machine Learning | Deep Learning

**Language:** Python
