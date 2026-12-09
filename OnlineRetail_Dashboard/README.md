# Online Retail Sales Analytics Dashboard

An interactive Business Intelligence and Sales Performance dashboard built with **Python**, **Streamlit**, **Pandas**, **NumPy**, and **Plotly** using the cleaned Online Retail dataset (`OnlineRetail_Cleaned.csv`).

## Project Structure

```text
OnlineRetail_Dashboard/
│
├── app.py
├── requirements.txt
├── OnlineRetail_Cleaned.csv
└── README.md
```

## Features

- **Executive KPIs:** Total Revenue, Total Orders, Total Customers, Total Products, Total Quantity Sold, and Average Order Value — computed dynamically from filtered records.
- **Executive Summary:** Filter-aware revenue and complete-month growth comparison, top 5 countries, top 10 products, monthly trends, customer repeat-purchase insights, and automatically generated business findings. Product rankings can be switched between quantity and revenue.
- **Interactive Sidebar Filters:** Country, Date Range, Product Description search/select, Invoice Number filter, Year, Month, and Transaction Type.
- **12 Interactive Plotly Charts, including:**
  1. Top 10 Countries by Revenue (Bar)
  2. Revenue Contribution by Country (Donut/Pie)
  3. Monthly Revenue Trends (Line)
  4. Quantity Distribution (Histogram)
  5. Quantity vs UnitPrice (Scatter)
  6. Top 10 Best-Selling Products (Bar)
  7. Daily Sales Trends (Line)
  8. Monthly Order Count (Bar)
  9. Executive Top 5 Countries by Revenue (Bar)
  10. Executive Top 10 Products (Bar, toggle between quantity and revenue)
  11. Executive Monthly Revenue Trend (Line)
  12. Identified Customer Order Frequency (Bar)
- **Interactive Data Explorer:** Keyword search, multi-column sorting, pagination, and filtered CSV download.

## Installation & Running

```powershell
cd OnlineRetail_Dashboard
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open in your browser: http://localhost:8501

## Stopping & Restarting the Server

- **Stop:** Press `Ctrl + C` in the terminal running Streamlit (or terminate the Streamlit process).
- **Restart:** Run `python -m streamlit run app.py` again from inside `OnlineRetail_Dashboard/`.
