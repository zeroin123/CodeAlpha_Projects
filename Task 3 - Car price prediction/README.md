# Task 3 - Car Price Prediction with Machine Learning
### CodeAlpha Data Science Internship

---

## 📋 Project Overview

This project trains regression models to **predict the selling price of used cars** based on features including present market price, fuel type, transmission type, kilometers driven, age of the car, seller type, and number of previous owners.

---

## 📁 Repository Structure

```
├── car_price_prediction.ipynb   # Main Jupyter notebook
├── car data.csv                 # Raw dataset (in parent directory)
└── README.md
```

---

## 📊 Dataset

| Field | Detail |
|---|---|
| **File** | `car data.csv` |
| **Rows** | 301 |
| **Columns** | 9 |
| **Car_Name** | Model name of the car |
| **Year** | Year the car was originally purchased |
| **Selling_Price** | Price at which the car is being sold (lakhs) - **target variable** |
| **Present_Price** | Current ex-showroom price (lakhs) |
| **Driven_kms** | Total kilometers driven |
| **Fuel_Type** | Petrol / Diesel / CNG |
| **Selling_type** | Sold by Dealer or Individual |
| **Transmission** | Manual or Automatic |
| **Owner** | Number of previous owners |

---

## 🛠️ Libraries Used

```python
pandas              # data loading and manipulation
numpy               # numerical operations
matplotlib          # base plotting
seaborn             # statistical visualisations
scikit-learn        # preprocessing, model training, and evaluation
```

---

## 🔄 Feature Engineering & Preprocessing

1. **Created `Car_Age`** - derived as `df['Year'].max() - Year` (reference year: 2018, the latest year in the dataset); reflects the car's actual age at the time of sale, not today
2. **Dropped `Car_Name`** - too many unique string values, not encodable simply without target encoding
3. **Dropped `Year`** - replaced by `Car_Age`
4. **Label-encoded** `Fuel_Type`, `Selling_type`, and `Transmission` to numeric values
5. **Train/test split** - 80% training, 20% test (random state = 42)

---

## 📈 Analysis Sections

### 1. Exploratory Data Analysis
- Distribution histogram and box plot of `Selling_Price`
- Count plots for all three categorical features
- Box plots: Selling Price by Fuel Type and Transmission
- Scatter plots: Present Price vs Selling Price (coloured by Fuel Type), Driven KMs vs Selling Price (coloured by Transmission)
- Correlation heatmap after encoding

### 2. Model Training
Three regression models trained and compared:

| Model | Description |
|---|---|
| **Linear Regression** | Baseline linear model |
| **Random Forest Regressor** | Ensemble of 200 decision trees; robust to outliers |
| **Gradient Boosting Regressor** | Sequential boosting of weak learners; typically achieves high accuracy |

### 3. Model Evaluation

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error - average prediction error in lakhs |
| **RMSE** | Root Mean Squared Error - heavier penalty for large errors |
| **R²** | Coefficient of Determination - proportion of price variance explained |

### 4. Visualisations
- R² comparison bar chart across all three models
- Actual vs Predicted scatter plot for the best-performing model
- Feature importance bar chart (Random Forest)

---

## 💡 Key Findings

| Insight | Detail |
|---|---|
| **Linear Regression won (R² = 0.74)** | The data has a largely linear structure; simpler model outperformed both ensemble models |
| **Random Forest underperformed (R² = 0.52)** | Overfits on the small dataset (~300 rows); high variance, poor generalisation |
| **Gradient Boosting was middle ground (R² = 0.68)** | Regularisation helped vs Random Forest, but still could not beat Linear Regression |
| **Present Price is top predictor** | Ex-showroom price is a strong proxy for the car's brand and segment |
| **Car Age drives depreciation** | Older cars sell for significantly less; calculated from 2018 (dataset reference year) |
| **Diesel > Petrol resale value** | Diesel cars command higher median selling prices in the Indian market |
| **Automatic > Manual pricing** | Automatic cars sell at a premium reflecting their market positioning |
| **Single test split used** | Results are from one 80/20 split; 5-Fold CV in the notebook gives a more reliable estimate |

---

## ▶️ How to Run

1. Clone the repository
2. Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```
3. Ensure `car data.csv` is in the **parent directory** of the notebook
4. Open and run `car_price_prediction.ipynb` top to bottom

---

## 📌 Notes

- The dataset path is set to `../car data.csv` - the CSV lives one level above the notebook folder
- `Car_Age` is calculated using `df['Year'].max()` as the reference year (2018), so it reflects the car's age at the time of sale rather than its age today
- Random state is fixed at 42 for full reproducibility
