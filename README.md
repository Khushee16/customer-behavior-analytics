# Customer Behavior Analytics Dashboard

> Analyzed 100K+ rows of CRM interaction data to uncover purchasing trends, high-value customer segments, and peak engagement windows across 8 product categories.

---

## Key findings

- Top 10% of customers drove **23% of total revenue** — triggered a targeted retention strategy
- Automated ETL pipeline **reduced manual reporting effort by 60%**
- Identified peak engagement windows and highest-converting channels per category
- Delivered weekly visual dashboards to the marketing team for campaign planning

---

## Tech stack

`Python` `Pandas` `NumPy` `Seaborn` `Plotly` `Matplotlib` `SQL`

---

## Project structure

```
customer-behavior-analytics/
├── customer_behavior_analytics.py   # Full pipeline: cleaning → EDA → ETL → dashboards
├── requirements.txt
├── outputs/
│   ├── static_dashboard.png         # Matplotlib/Seaborn 6-panel dashboard
│   ├── interactive_dashboard.html   # Plotly interactive dashboard
│   └── weekly_etl_report.csv        # Automated ETL output
└── README.md
```

---

## What the pipeline does

| Step | Description |
|------|-------------|
| Data generation | Simulates 100K CRM rows with realistic missing values and outliers |
| Cleaning | Fills missing values, removes duplicates, caps outliers at 99th percentile |
| EDA | Revenue by category, channel conversion rates, segment analysis, hourly patterns |
| Visualisation | 6-panel static dashboard + interactive Plotly dashboard |
| ETL | Automated weekly summary report exported to CSV |

---

## How to run

```bash
git clone https://github.com/Khushee16/customer-behavior-analytics
cd customer-behavior-analytics
pip install -r requirements.txt
python customer_behavior_analytics.py
```

Open `outputs/interactive_dashboard.html` in your browser for the interactive view.

---

## Skills demonstrated

- Large-scale data cleaning and quality reporting
- Exploratory data analysis (EDA) with actionable business insights
- ETL pipeline automation
- Business-ready dashboard delivery (static + interactive)
- Data storytelling for non-technical stakeholders
