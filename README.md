# 🦟 Malaria Case Estimation — Predictive Modelling

A machine learning project that predicts **WHO-estimated malaria cases** per country using a Random Forest model trained on surveillance and epidemiological data from 107 countries across 6 WHO regions.

---

## 📌 Problem Statement

The WHO uses complex epidemiological models to estimate the **true malaria burden** — which is significantly higher than what national health systems actually report. Many countries lack the capacity to run these models independently.

This project asks:

> *Can we accurately predict the WHO's estimated malaria case count using only reported surveillance data and prior-year estimates — without running the full WHO model?*

This is useful for rapid burden estimation, resource allocation decisions, and understanding where surveillance systems are weakest.

---

## 📁 Dataset

Three CSV files sourced from the **WHO Global Malaria Programme**:

| File | Description | Years Covered |
|------|-------------|---------------|
| `estimated_numbers.csv` | WHO modelled case & death estimates (median) | 2010–2017 |
| `incidence_per_1000_pop_at_risk.csv` | Malaria incidence rate per 1,000 people at risk | 2000–2018 |
| `reported_numbers.csv` | Cases & deaths reported by national health systems | 2000–2017 |

**Scope:** 107 countries · 6 WHO regions · 856 country-year observations (after merging)

> **Data source:** [WHO Global Malaria Programme](https://www.who.int/teams/global-malaria-programme)

---

## 🔑 Key EDA Findings

- The **African Region** carries over 90% of the global estimated malaria burden across all years
- **Nigeria and DRC** alone account for roughly 40% of total global cases
- The **median reporting ratio is ~0.3** — meaning national health systems detect only about 30% of true cases on average, highlighting a massive surveillance gap
- Global estimated cases show a **gradual declining trend** from 2010 to 2017, reflecting progress in malaria control efforts

---

## 🛠️ Feature Engineering

All features are constructed to avoid **data leakage** — only information that would realistically be available before the WHO model runs is used.

The most important features are **lag features** (prior-year values), because malaria burden is highly persistent year-over-year within countries.

| Feature | Description |
|---------|-------------|
| `lag1_estimated_cases` | Last year's WHO estimated cases ⭐ most important |
| `lag2_estimated_cases` | WHO estimated cases from two years ago |
| `incidence_per_1000` | Current year incidence rate per 1,000 at risk |
| `reported_cases` | Cases reported by the national health system |
| `reported_deaths` | Deaths reported by the national health system |
| `lag1_incidence` | Incidence rate from the previous year |
| `lag1_reported_cases` | Reported cases from the previous year |
| `yoy_reported_change` | Year-over-year change in reported cases (trend signal) |
| `yoy_incidence_change` | Year-over-year change in incidence rate |
| `region_encoded` | WHO Region encoded as a number |
| `country_encoded` | Country encoded as a number |
| `Year` | The calendar year (captures global time trend) |

> **Note on leakage:** `estimated_cases_min/max` and `estimated_deaths_min/max` are outputs of the same WHO model that produces our target variable. Including them would give artificially perfect results (R²=1.0). They are intentionally excluded.

---

## 🤖 Model

### Algorithm — Random Forest Regressor

A Random Forest builds **300 independent decision trees**, each trained on a random sample of the data using a random subset of features. The final prediction is the **average across all 300 trees**. This ensemble approach reduces overfitting and produces stable, reliable predictions.

```python
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=300,   # 300 decision trees
    random_state=42,    # reproducibility
    n_jobs=-1           # use all CPU cores
)
rf_model.fit(X_train, y_train)
```

### Train / Test Split Strategy

A **temporal split** is used — never a random shuffle — because this is time-series data:

| Split | Years | Rows |
|-------|-------|------|
| Training | 2012–2015 | 428 |
| Test | 2016–2017 | 214 |

Training on past years and testing on future years simulates a real forecasting scenario.

---

## 📊 Results

### Training Set Performance

| Metric | Value |
|--------|-------|
| MAE | ~69,000 cases |
| RMSE | ~226,000 cases |
| R² | 0.9994 |

### Test Set Performance (Unseen Data)

| Metric | Value |
|--------|-------|
| MAE | ~129,000 cases |
| RMSE | ~369,000 cases |
| R² | **0.9962** |

The small drop from training R² (0.9994) to test R² (0.9962) confirms the model **generalises well** and is not overfitting.

### Feature Importance

The two lag features dominate the model's decisions:

- `lag1_estimated_cases` — ~59% importance
- `lag2_estimated_cases` — ~36% importance

**Key insight:** ~95% of the model's predictive power comes from the prior two years of WHO estimates. This confirms that malaria burden is geographically persistent — a country's case count changes slowly from year to year. The model has essentially learned this epidemiological regularity.

---

## 🎯 Prediction System

The project includes an interactive prediction function. Feed in 12 feature values and the trained model returns a predicted estimated case count with a burden classification:

```
🦟 MALARIA CASE PREDICTION SYSTEM
===============================================
  Incidence per 1,000 at risk  → 305.2
  Reported cases (this year)   → 2100000
  ...

  🎯 PREDICTION RESULT
===============================================
  Estimated Cases :        55,241,830
  In millions     :             55.24M
  Burden level    : 🔴 VERY HIGH burden
===============================================
```
---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/malaria-prediction.git
cd malaria-cases-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the notebook
jupyter notebook notebooks/malaria_prediction.ipynb
```

---

## 📦 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
jupyter>=1.0.0
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 💡 Limitations & Future Work

- The model relies heavily on prior-year WHO estimates as inputs. For a country with no prior estimate, performance would degrade — a cold-start limitation
- Future versions could incorporate **population data**, **intervention coverage** (bed nets, antimalarials), and **climate variables** (rainfall, temperature) as additional features
- A **time-series model** (e.g. LSTM or Prophet) could explicitly model the temporal structure rather than treating lag features as static inputs

---

Built as an end-to-end data science project.

**Tools used:** Python · pandas · scikit-learn · matplotlib · seaborn ·  
**Data source:** WHO Global Malaria Programme (2000–2017)

---

## 📄 License

This project is licensed under the MIT License.
