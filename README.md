# Instant CSV / Excel Cleaner & Auto-EDA Dashboard

🚀 **Live Web App:** https://instant-csv-cleaner-eda-w52rp4yssesbnklwltqpsw.streamlit.app/

A live, drag-and-drop Python & Streamlit web app that cleans messy CSV/Excel files in seconds:
- Exact duplicate removal
- Whitespace trimming & missing-token normalization (`?`, `unknown`, `None`)
- Automatic currency string parsing (`$`, `EUR`, `GBP`, `DZD`)
- Median / mode imputation & `[1%, 99%]` outlier capping
- 3 instant Auto-EDA charts + 1-click `.csv` and `.xlsx` export

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
