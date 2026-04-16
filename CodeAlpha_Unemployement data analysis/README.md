# Task 2 — Unemployment Analysis with Python
### CodeAlpha Data Science Internship

---

## 📋 Project Overview

This project analyzes monthly unemployment data across Indian states and union territories, spanning from **May 2019 to June 2020**. The analysis explores pre-Covid baselines, the impact of the Covid-19 lockdown, regional disparities, and the relationship between labour participation and unemployment vulnerability.

---

## 📁 Repository Structure

```
├── unemployment_analysis.ipynb   # Main Jupyter notebook
├── Unemployment in India.csv     # Raw dataset
└── README.md
```

---

## 📊 Dataset

| Field | Detail |
|---|---|
| **Source** | Centre for Monitoring Indian Economy (CMIE) |
| **File** | `Unemployment in India.csv` |
| **Period** | May 2019 — June 2020 |
| **Granularity** | Monthly, by State and Area (Rural / Urban) |
| **Columns** | Region, Date, Frequency, Unemployment Rate (%), Employed, Labour Participation Rate (%), Area |

---

## 🛠️ Libraries Used

```python
pandas       # data loading, cleaning, and manipulation
numpy        # numerical operations and conditional tagging
matplotlib   # base plotting
seaborn      # heatmaps and regression plots
```

---

## 🔄 Data Cleaning Steps

1. **Stripped whitespace** from column names and string values
2. **Renamed columns** to shorter, friendlier names
3. **Parsed dates** from string (`dd-mm-yyyy`) to `datetime64`
4. **Dropped fully blank rows** — rows where all values were `NaN` were being incorrectly flagged as duplicates
5. **Dropped partial rows** — rows missing values in the three core numeric columns
6. **Removed zero unemployment rows** — investigation revealed that `0.0%` entries were unreported values masked as zeros, not genuine data points (states like Puducherry had `0%` unemployment with labour participation of `~35-45%`, which is implausible)
7. **Added engineered columns:**
   - `YearMonth` — Period type for grouping (e.g. `2020-04`)
   - `Period` — Binary tag: `Pre-Covid` (before March 2020) or `During-Covid`

---

## 📈 Analysis Sections

### 1. National Unemployment Trend
Monthly average unemployment rate plotted over time with the Covid-19 period shaded, showing the sharp spike beginning in March 2020.

### 2. Covid-19 Impact
- Bar chart comparing average unemployment Pre-Covid vs During-Covid nationally
- Horizontal bar chart of the **top 10 worst-hit states** ranked by increase in unemployment rate (During minus Pre)

### 3. Regional Heatmap
A **Region × Month heatmap** revealing which states were chronically high before Covid and which spiked sharply during the lockdown period.

> Key finding: Tripura was a consistent outlier with high unemployment *before* Covid, suggesting a structural problem rather than a pandemic-driven one.

### 4. Labour Participation vs Covid Spike
Scatter plot with regression line investigating whether states with higher labour participation suffered bigger Covid unemployment spikes.

> Key finding: The regression line slopes slightly **downward** — the hypothesis was rejected. The Covid spike was driven by other factors (likely industry composition), not labour participation rate.

### 5. Rural vs Urban Unemployment
Time series comparing Rural and Urban unemployment rates, with Covid period shaded.

> Key finding: Urban workers were hit harder — Urban spiked from ~11% to ~29% (+18pp) vs Rural from ~9% to ~24% (+15pp), consistent with urban dependence on hospitality, retail and transport sectors that shut down completely.

### 6. Regional Rankings
Grouped horizontal bar charts showing the **top 10 highest** and **bottom 10 lowest** unemployment states, broken down by Rural vs Urban area.

### 7. Labour Participation Rate Over Time
Time series of Labour Participation Rate (Rural vs Urban) showing how workforce engagement changed across the Covid period, used to test whether the unemployment recovery was genuine or driven by discouraged workers dropping out of the labour force.

---

## 💡 Key Findings

| Insight | Detail |
|---|---|
| **Covid spike** | National average jumped from ~8% (Pre) to ~15% (During) |
| **Hardest hit states** | Puducherry, Jharkhand, Bihar, Tamil Nadu |
| **Structural unemployment** | Tripura had chronically high unemployment pre-Covid |
| **Urban more vulnerable** | Urban spike was ~3pp larger than Rural |
| **Labour participation ≠ vulnerability** | No meaningful correlation with Covid spike severity |
| **Labour participation dropped** | Confirming some of the unemployment "recovery" reflects discouraged workers leaving the workforce, not genuine job creation |

---

## ▶️ How to Run

1. Clone the repository
2. Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn
```
3. Place `Unemployment in India.csv` in the same directory as the notebook
4. Open and run `unemployment_analysis.ipynb` top to bottom

---

## 📌 Notes

- The seasonal trends analysis was intentionally skipped — the dataset only covers 8 of 12 months for 2019 and lumping Pre and During Covid months together would produce misleading seasonal patterns
- Zero unemployment values were treated as missing data after investigation confirmed they represent unreported months, not genuine full-employment scenarios
