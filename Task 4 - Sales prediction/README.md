# Task 4 - Sales Prediction Using Python
### CodeAlpha Data Science Internship

---

## 📋 Project Overview

This project builds regression models to **predict product sales** based on advertising spend across three media channels: **TV**, **Radio**, and **Newspaper**. The analysis identifies which advertising platforms have the strongest influence on sales and delivers actionable marketing insights.

---

## 📁 Repository Structure

```
├── sales_prediction.ipynb   # Main Jupyter notebook
├── Advertising.csv          # Raw dataset (in parent directory)
└── README.md
```

---

## 📊 Dataset

| Field | Detail |
|---|---|
| **File** | `Advertising.csv` |
| **Rows** | 200 |
| **Columns** | TV, Radio, Newspaper, Sales |
| **TV** | Advertising budget spent on TV (thousands of dollars) |
| **Radio** | Advertising budget spent on Radio (thousands of dollars) |
| **Newspaper** | Advertising budget spent on Newspaper (thousands of dollars) |
| **Sales** | Product sales in units (thousands) - **target variable** |

---

## 🛠️ Libraries Used

```python
pandas              # data loading and manipulation
numpy               # numerical operations
matplotlib          # base plotting
seaborn             # statistical visualisations
scikit-learn        # model training and evaluation
```

---

## 🔄 Data Preprocessing

1. **Loaded dataset** with index column dropped
2. **Verified data quality** - no missing values or duplicate rows found
3. **Defined features** - TV, Radio, Newspaper as input features
4. **Defined target** - Sales as the output variable
5. **Train/test split** - 80% training, 20% test (random state = 42)

---

## 📈 Analysis Sections

### 1. Exploratory Data Analysis
- Distribution histograms with KDE curves for all four columns
- Correlation heatmap showing pairwise Pearson correlations
- Scatter plots with regression trend lines: each ad channel vs Sales
- Pairplot for a comprehensive view of all relationships

### 2. Model Training
Three regression models trained and compared:

| Model | Description |
|---|---|
| **Linear Regression** | Baseline linear model |
| **Random Forest Regressor** | Ensemble of 200 decision trees; captures non-linear patterns |
| **Ridge Regression** | Linear model with L2 regularisation (α = 1.0) |

### 3. Model Evaluation

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error - average magnitude of prediction error |
| **RMSE** | Root Mean Squared Error - penalises large errors more heavily |
| **R²** | Coefficient of Determination - proportion of variance explained |

### 4. Visualisations
- R² comparison bar chart across all three models
- Actual vs Predicted scatter plot for the best-performing model
- Feature importance bar chart (Random Forest)

---

## 💡 Key Findings

| Insight | Detail |
|---|---|
| **TV is the strongest driver** | Highest correlation (~0.78) with Sales and top feature importance score |
| **Radio has moderate impact** | Positive correlation, second most important feature |
| **Newspaper has minimal effect** | Lowest correlation and feature importance - budget may be better spent elsewhere |
| **Non-linearity present** | Random Forest outperforms linear models, indicating non-linear advertising effects |

---

## ▶️ How to Run

1. Clone the repository
2. Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```
3. Ensure `Advertising.csv` is in the **parent directory** of the notebook
4. Open and run `sales_prediction.ipynb` top to bottom

---

## 📌 Notes

- The dataset path is set to `../Advertising.csv` - the CSV lives one level above the notebook folder
- Random state is fixed at 42 for full reproducibility across runs
