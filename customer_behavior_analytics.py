"""
Customer Behavior Analytics Dashboard
======================================
Analyzes 100K+ rows of CRM interaction data to uncover purchasing trends,
high-value customer segments, and engagement patterns.

Author: Khushi Khatri
Stack : Python, Pandas, NumPy, Seaborn, Plotly, Matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── 1. Data Generation (simulates real CRM export) ───────────────────────────
def generate_crm_data(n=100_000):
    categories   = ["Healthcare","Skincare","Jewelry","Marketing",
                     "Lighting","Dental","Sleep Solutions","E-Commerce"]
    channels     = ["Email","Social Media","Paid Ads","Organic Search","Referral"]
    segments     = ["Premium","Regular","Occasional","New"]

    dates = pd.date_range("2022-01-01", "2023-12-31", periods=n)

    df = pd.DataFrame({
        "customer_id"    : np.arange(1, n + 1),
        "date"           : np.random.choice(dates, n),
        "category"       : np.random.choice(categories, n, p=[.18,.15,.12,.13,.10,.10,.10,.12]),
        "channel"        : np.random.choice(channels,   n, p=[.30,.25,.20,.15,.10]),
        "segment"        : np.random.choice(segments,   n, p=[.10,.40,.30,.20]),
        "revenue"        : np.random.exponential(120, n).round(2),
        "session_minutes": np.random.exponential(8, n).round(1),
        "pages_viewed"   : np.random.randint(1, 15, n),
        "converted"      : np.random.binomial(1, 0.18, n),
        "repeat_purchase": np.random.binomial(1, 0.35, n),
    })

    # Introduce realistic missing values
    df.loc[np.random.choice(df.index, 800,  replace=False), "session_minutes"] = np.nan
    df.loc[np.random.choice(df.index, 400,  replace=False), "revenue"]         = np.nan
    df.loc[np.random.choice(df.index, 1200, replace=False), "pages_viewed"]    = np.nan

    # Introduce outliers
    df.loc[np.random.choice(df.index, 50, replace=False), "revenue"] = np.random.uniform(5000, 15000, 50)

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["hour"]  = np.random.randint(0, 24, n)
    return df


# ── 2. Data Cleaning & ETL ───────────────────────────────────────────────────
def clean_data(df):
    print("=" * 55)
    print("DATA QUALITY REPORT")
    print("=" * 55)
    print(f"Raw rows            : {len(df):,}")
    print(f"Missing values      :\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    # Fill missing numerics with median
    for col in ["session_minutes", "revenue", "pages_viewed"]:
        df[col].fillna(df[col].median(), inplace=True)

    # Remove duplicates
    before = len(df)
    df.drop_duplicates(subset="customer_id", inplace=True)
    print(f"\nDuplicates removed  : {before - len(df):,}")

    # Cap outliers at 99th percentile
    cap = df["revenue"].quantile(0.99)
    outliers = (df["revenue"] > cap).sum()
    df["revenue"] = df["revenue"].clip(upper=cap)
    print(f"Outliers capped     : {outliers:,}  (cap = ${cap:.2f})")
    print(f"Clean rows          : {len(df):,}")
    print("=" * 55)
    return df


# ── 3. Exploratory Data Analysis ─────────────────────────────────────────────
def run_eda(df):
    print("\n📊 KEY METRICS")
    print("-" * 40)
    total_rev   = df["revenue"].sum()
    avg_rev     = df["revenue"].mean()
    conv_rate   = df["converted"].mean() * 100
    repeat_rate = df["repeat_purchase"].mean() * 100

    print(f"Total Revenue       : ${total_rev:,.0f}")
    print(f"Avg Order Value     : ${avg_rev:.2f}")
    print(f"Conversion Rate     : {conv_rate:.1f}%")
    print(f"Repeat Purchase Rate: {repeat_rate:.1f}%")

    # Revenue concentration (Pareto)
    df_sorted   = df.sort_values("revenue", ascending=False).reset_index(drop=True)
    top_10_pct  = int(len(df) * 0.10)
    top10_share = df_sorted.iloc[:top_10_pct]["revenue"].sum() / total_rev * 100
    print(f"\n⭐ Top 10% customers drive {top10_share:.0f}% of total revenue")

    # Peak engagement hours
    hourly = df.groupby("hour")["session_minutes"].mean()
    peak   = hourly.idxmax()
    print(f"⭐ Peak engagement hour: {peak}:00 ({hourly[peak]:.1f} min avg session)")

    return df_sorted, top10_share


# ── 4. Visualisations ────────────────────────────────────────────────────────
def plot_static(df):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Customer Behavior Analytics Dashboard", fontsize=16, fontweight="bold", y=1.01)
    palette = "Blues_d"

    # 1 Revenue by category
    cat_rev = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    axes[0,0].barh(cat_rev.index, cat_rev.values, color=sns.color_palette("Blues_d", len(cat_rev)))
    axes[0,0].set_title("Revenue by Product Category")
    axes[0,0].set_xlabel("Total Revenue ($)")

    # 2 Channel conversion rates
    ch_conv = df.groupby("channel")["converted"].mean().sort_values(ascending=False) * 100
    axes[0,1].bar(ch_conv.index, ch_conv.values, color=sns.color_palette("Greens_d", len(ch_conv)))
    axes[0,1].set_title("Conversion Rate by Channel (%)")
    axes[0,1].set_xticklabels(ch_conv.index, rotation=25, ha="right")
    axes[0,1].set_ylabel("Conversion Rate (%)")

    # 3 Revenue distribution by segment
    sns.boxplot(data=df, x="segment", y="revenue", ax=axes[0,2], palette="Set2")
    axes[0,2].set_title("Revenue Distribution by Segment")
    axes[0,2].set_xlabel("Customer Segment")

    # 4 Monthly revenue trend
    monthly = df.groupby("month")["revenue"].sum()
    axes[1,0].plot(monthly.index, monthly.values, marker="o", color="#1a5fa8", linewidth=2)
    axes[1,0].fill_between(monthly.index, monthly.values, alpha=0.15, color="#1a5fa8")
    axes[1,0].set_title("Monthly Revenue Trend")
    axes[1,0].set_xlabel("Month")
    axes[1,0].set_ylabel("Revenue ($)")

    # 5 Heatmap: category × channel conversion
    heatmap_data = df.pivot_table(values="converted", index="category",
                                  columns="channel", aggfunc="mean") * 100
    sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap="YlOrRd",
                ax=axes[1,1], cbar_kws={"label": "Conv. Rate (%)"})
    axes[1,1].set_title("Conversion Rate: Category × Channel")

    # 6 Hourly engagement pattern
    hourly = df.groupby("hour")["session_minutes"].mean()
    axes[1,2].plot(hourly.index, hourly.values, color="#e05c2a", linewidth=2)
    axes[1,2].axvline(hourly.idxmax(), color="gray", linestyle="--", alpha=0.6)
    axes[1,2].set_title("Avg Session Duration by Hour of Day")
    axes[1,2].set_xlabel("Hour (24h)")
    axes[1,2].set_ylabel("Avg Session (min)")

    plt.tight_layout()
    plt.savefig("outputs/static_dashboard.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Static dashboard saved → outputs/static_dashboard.png")


def plot_interactive(df):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Revenue by Category", "Channel Conversion Rate (%)",
                         "Revenue Trend (Monthly)", "Customer Segment Breakdown"),
        specs=[[{"type":"bar"},{"type":"bar"}],[{"type":"scatter"},{"type":"pie"}]]
    )

    cat_rev = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    fig.add_trace(go.Bar(x=cat_rev.index, y=cat_rev.values, name="Revenue",
                         marker_color="#1a5fa8"), row=1, col=1)

    ch_conv = df.groupby("channel")["converted"].mean().sort_values(ascending=False) * 100
    fig.add_trace(go.Bar(x=ch_conv.index, y=ch_conv.values, name="Conv. Rate",
                         marker_color="#1D9E75"), row=1, col=2)

    monthly = df.groupby("month")["revenue"].sum()
    fig.add_trace(go.Scatter(x=monthly.index, y=monthly.values, mode="lines+markers",
                             name="Monthly Rev", line=dict(color="#e05c2a", width=2)), row=2, col=1)

    seg_rev = df.groupby("segment")["revenue"].sum()
    fig.add_trace(go.Pie(labels=seg_rev.index, values=seg_rev.values, name="Segments"), row=2, col=2)

    fig.update_layout(height=700, title_text="Customer Behavior Analytics — Interactive Dashboard",
                      showlegend=False)
    fig.write_html("outputs/interactive_dashboard.html")
    print("✅ Interactive dashboard saved → outputs/interactive_dashboard.html")


# ── 5. ETL Pipeline ──────────────────────────────────────────────────────────
def run_etl_pipeline(df):
    """Simulates weekly ETL report delivery."""
    print("\n🔄 Running ETL Pipeline...")
    summary = df.groupby(["category","channel"]).agg(
        total_revenue   = ("revenue","sum"),
        avg_revenue     = ("revenue","mean"),
        total_customers = ("customer_id","count"),
        conversion_rate = ("converted","mean"),
        repeat_rate     = ("repeat_purchase","mean"),
    ).round(2).reset_index()
    summary["week_generated"] = pd.Timestamp.now().strftime("%Y-%m-%d")
    summary.to_csv("outputs/weekly_etl_report.csv", index=False)
    print(f"✅ ETL report saved → outputs/weekly_etl_report.csv  ({len(summary)} rows)")
    return summary


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)

    print("🚀 Customer Behavior Analytics Pipeline\n")

    df = generate_crm_data(100_000)
    df = clean_data(df)
    df_sorted, top10_share = run_eda(df)

    plot_static(df)
    plot_interactive(df)
    run_etl_pipeline(df)

    print("\n✅ All done! Check the outputs/ folder.")
