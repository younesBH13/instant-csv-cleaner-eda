"""Instant CSV / Excel Cleaner & Auto-EDA Dashboard — Free Lead-Magnet Web App."""

from __future__ import annotations

import io
import re
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Instant CSV & Excel Cleaner | Younes Belhadj",
    page_icon="🧹",
    layout="wide",
)

# Top Lead-Generation CTA Banner
st.markdown(
    """
    <div style="background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%); padding: 18px 24px; border-radius: 12px; color: #F8FAFC; margin-bottom: 18px;">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;">
            <div>
                <h2 style="margin:0; color:#FFFFFF; font-size:1.35rem;">🧹 Instant CSV / Excel Cleaner & Auto-EDA Studio</h2>
                <p style="margin:4px 0 0 0; color:#CBD5E1; font-size:0.95rem;">
                    Built by <b>Younes Belhadj</b> — Upload any messy CSV/Excel file for instant deduplication, currency parsing, missing-value imputation &amp; charts.
                </p>
            </div>
            <div style="display:flex; gap:10px; flex-wrap:wrap;">
                <a href="https://comeup.com/fr/service/577540/nettoyer-vos-donnees-excel-csv-et-creer-des-graphiques-python-professionnels" target="_blank"
                   style="background:#10B981; color:#FFFFFF; padding:9px 16px; border-radius:8px; text-decoration:none; font-weight:600; font-size:0.9rem;">
                   Hire Me on ComeUp ($15)
                </a>
                <a href="https://www.kaggle.com/younesbelhadj" target="_blank"
                   style="background:#3B82F6; color:#FFFFFF; padding:9px 16px; border-radius:8px; text-decoration:none; font-weight:600; font-size:0.9rem;">
                   Kaggle Portfolio
                </a>
                <a href="https://github.com/younesBH13" target="_blank"
                   style="background:#334155; color:#FFFFFF; padding:9px 16px; border-radius:8px; text-decoration:none; font-weight:600; font-size:0.9rem;">
                   GitHub
                </a>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def make_demo_dirty_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 1200
    cats = ["Skincare", "skincare ", "PERFUME", "Coffee", "Candles", "Apparel"]
    channels = ["Instagram", "TikTok", "Google Ads", "Email", None]
    df = pd.DataFrame({
        "order_id": [f"ORD-{1000 + i}" for i in range(n)],
        "category": rng.choice(cats, size=n),
        "channel": rng.choice(channels, size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10]),
        "price_raw": [f"${v:.2f}" if i % 3 else f"{v:.2f} EUR" for i, v in enumerate(rng.lognormal(3.4, 0.45, n))],
        "quantity": rng.choice([1, 2, 3, 4, -1], size=n, p=[0.45, 0.25, 0.15, 0.10, 0.05]),
        "customer_age": np.where(rng.random(n) < 0.08, np.nan, rng.integers(19, 64, n)),
    })
    df.loc[rng.choice(n, 45, replace=False), "price_raw"] = "$9999.00"
    dupes = df.sample(65, random_state=42)
    return pd.concat([df, dupes], ignore_index=True)


def clean_dataframe(
    raw: pd.DataFrame,
    drop_dupes: bool,
    trim_text: bool,
    parse_currency: bool,
    missing_strategy: str,
    winsorize: bool,
) -> Tuple[pd.DataFrame, dict]:
    df = raw.copy()
    stats = {
        "raw_rows": int(len(raw)),
        "raw_cols": int(raw.shape[1]),
        "missing_before": int(raw.isna().sum().sum()),
        "duplicates_removed": 0,
        "currency_cols_parsed": 0,
        "outliers_capped": 0,
    }

    if drop_dupes:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        stats["duplicates_removed"] = int(before - len(df))

    if trim_text:
        for col in df.select_dtypes(include=["object", "string"]).columns:
            s = df[col].astype("string").str.strip()
            s = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "unknown": pd.NA, "Unknown": pd.NA, "?": pd.NA})
            df[col] = s

    if parse_currency:
        currency_pattern = re.compile(r"^\s*[\$\€\£]?\s*-?\d[\d,]*(\.\d+)?\s*(USD|EUR|GBP|DZD)?\s*$", re.I)
        for col in df.select_dtypes(include=["object", "string"]).columns:
            non_null = df[col].dropna().astype(str)
            if len(non_null) == 0:
                continue
            sample = non_null.head(200)
            match_rate = sample.str.match(currency_pattern).mean()
            if match_rate >= 0.75:
                cleaned = non_null.str.replace(r"[^0-9.\-]", "", regex=True)
                parsed = pd.to_numeric(df[col].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
                if parsed.notna().mean() >= 0.70:
                    df[col] = parsed
                    stats["currency_cols_parsed"] += 1

    if missing_strategy == "Drop rows with missing values":
        df = df.dropna().reset_index(drop=True)
    elif missing_strategy == "Impute (Median for numbers, Mode/'Unknown' for text)":
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                med = df[col].median()
                df[col] = df[col].fillna(0 if pd.isna(med) else med)
            else:
                mode_vals = df[col].mode(dropna=True)
                fill_val = mode_vals.iloc[0] if len(mode_vals) > 0 else "Unknown"
                df[col] = df[col].fillna(fill_val)

    if winsorize:
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].nunique(dropna=True) > 10:
                q01, q99 = df[col].quantile(0.01), df[col].quantile(0.99)
                capped = int(((df[col] < q01) | (df[col] > q99)).sum())
                if capped > 0:
                    df[col] = df[col].clip(lower=q01, upper=q99)
                    stats["outliers_capped"] += capped

    stats["cleaned_rows"] = int(len(df))
    stats["missing_after"] = int(df.isna().sum().sum())
    return df, stats


# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Cleaning Pipeline Options")
    use_demo = st.checkbox("Use built-in messy demo dataset (1,265 rows)", value=True)
    drop_dupes = st.checkbox("Remove exact duplicate rows", value=True)
    trim_text = st.checkbox("Trim whitespace & normalize missing tokens (?, unknown)", value=True)
    parse_currency = st.checkbox("Auto-parse currency strings ($ / EUR / GBP)", value=True)
    missing_strategy = st.selectbox(
        "Missing value handling",
        [
            "Impute (Median for numbers, Mode/'Unknown' for text)",
            "Drop rows with missing values",
            "Keep missing values as-is",
        ],
    )
    winsorize = st.checkbox("Cap extreme numeric outliers [1%, 99%]", value=True)
    st.markdown("---")
    st.caption("Need custom Python scripts, Power BI dashboards, or ML models? Reach out via the buttons above.")

uploaded = st.file_uploader("Upload your CSV or Excel file (.csv, .xlsx, .xls)", type=["csv", "xlsx", "xls"])

raw_df = None
if uploaded is not None:
    try:
        if uploaded.name.lower().endswith(".csv"):
            raw_df = pd.read_csv(uploaded)
        else:
            raw_df = pd.read_excel(uploaded)
    except Exception as exc:
        st.error(f"Could not read file: {exc}")
elif use_demo:
    raw_df = make_demo_dirty_df()

if raw_df is None:
    st.info("Upload a CSV/Excel file above or enable the demo dataset in the sidebar to begin.")
    st.stop()

clean_df, stats = clean_dataframe(
    raw_df, drop_dupes, trim_text, parse_currency, missing_strategy, winsorize
)

# KPI Row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Raw Rows", f"{stats['raw_rows']:,}")
c2.metric("Clean Rows", f"{stats['cleaned_rows']:,}")
c3.metric("Duplicates Removed", f"{stats['duplicates_removed']:,}")
c4.metric("Missing Resolved", f"{max(0, stats['missing_before'] - stats['missing_after']):,}")
c5.metric("Outliers Capped", f"{stats['outliers_capped']:,}")

# Downloads
d1, d2 = st.columns(2)
csv_bytes = clean_df.to_csv(index=False).encode("utf-8")
d1.download_button("⬇️ Download Cleaned CSV", data=csv_bytes, file_name="cleaned_data.csv", mime="text/csv", use_container_width=True)

xlsx_buf = io.BytesIO()
with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
    clean_df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
d2.download_button(
    "⬇️ Download Cleaned Excel (.xlsx)",
    data=xlsx_buf.getvalue(),
    file_name="cleaned_data.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True,
)

# 3 Auto-EDA Charts
st.subheader("📊 Automated Exploratory Data Analysis (Auto-EDA)")
num_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in clean_df.select_dtypes(include=["object", "string", "category"]).columns if 2 <= clean_df[c].nunique() <= 20]

fig_cols = st.columns(3)

# Chart 1: Quality Audit Summary
with fig_cols[0]:
    fig, ax = plt.subplots(figsize=(5, 3.8))
    labels = ["Missing Fixed", "Dupes Removed", "Outliers Capped"]
    vals = [
        max(0, stats["missing_before"] - stats["missing_after"]),
        stats["duplicates_removed"],
        stats["outliers_capped"],
    ]
    bars = ax.bar(labels, vals, color=["#3B82F6", "#6366F1", "#10B981"])
    ax.set_title("1. Data Quality Fixes Applied", fontweight="bold")
    ax.tick_params(axis="x", rotation=15, labelsize=8.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals + [1]) * 0.03, f"{v:,}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(vals + [5]) * 1.18)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Chart 2: Top Numeric Distribution
with fig_cols[1]:
    fig, ax = plt.subplots(figsize=(5, 3.8))
    if num_cols:
        target_num = num_cols[0]
        sns.histplot(clean_df[target_num].dropna(), bins=25, kde=True, color="#0EA5E9", ax=ax)
        ax.set_title(f"2. Distribution: {target_num}", fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No numeric columns detected", ha="center", va="center")
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Chart 3: Top Categorical Breakdown or Correlation
with fig_cols[2]:
    fig, ax = plt.subplots(figsize=(5, 3.8))
    if cat_cols:
        target_cat = cat_cols[0]
        vc = clean_df[target_cat].value_counts().head(8).sort_values()
        ax.barh(vc.index.astype(str), vc.values, color="#8B5CF6")
        ax.set_title(f"3. Top Segments: {target_cat}", fontweight="bold")
    elif len(num_cols) >= 2:
        sns.heatmap(clean_df[num_cols[:6]].corr(), annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax)
        ax.set_title("3. Numeric Correlation Matrix", fontweight="bold")
    else:
        ax.text(0.5, 0.5, "Upload multi-column data for segment chart", ha="center", va="center")
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with st.expander("🔍 Preview Cleaned Dataset (Top 50 Rows)"):
    st.dataframe(clean_df.head(50), use_container_width=True)
