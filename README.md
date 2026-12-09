# 🛒 Online Retail Data Analysis & Interactive Dashboard

## 📌 Project Overview

The **Online Retail Data Analysis** project focuses on analyzing online retail transaction data using Python, Pandas, NumPy, and Streamlit.

The main objective of this project is to clean, manipulate, analyze, and visualize retail transaction data to identify meaningful business insights, understand customer purchasing behavior, and monitor sales performance.

An interactive web-based dashboard is developed using Streamlit and Plotly to present key performance indicators (KPIs), sales trends, product performance, and country-wise revenue analysis.

---

## 🎯 Project Objectives

- Perform data cleaning and preprocessing.
- Identify and handle missing values.
- Detect and remove duplicate records where appropriate.
- Standardize dataset values and column formats.
- Transform raw data into meaningful analytical information.
- Perform Exploratory Data Analysis (EDA).
- Calculate important business KPIs.
- Visualize sales and revenue performance.
- Develop an interactive dashboard.
- Generate actionable business insights.

---

## 📂 Dataset Information

**Dataset Name:** Online Retail Dataset

**Total Columns:** 8

| S.No | Column Name | Description |
|---|---|---|
| 1 | InvoiceNo | Unique invoice number for each transaction |
| 2 | StockCode | Product identification code |
| 3 | Description | Product description |
| 4 | Quantity | Number of products purchased or returned |
| 5 | InvoiceDate | Date and time of transaction |
| 6 | UnitPrice | Price per unit of product |
| 7 | CustomerID | Unique customer identification number |
| 8 | Country | Country where the customer is located |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Streamlit | Interactive dashboard development |
| Google Colab | Data analysis and experimentation |
| Git & GitHub | Version control and project hosting |

---

## 🔄 Project Workflow

The project follows these major stages:

1. Dataset Collection
2. Data Understanding
3. Data Cleaning
4. Data Standardization
5. Data Transformation
6. Exploratory Data Analysis (EDA)
7. Statistical Analysis
8. Data Visualization
9. Interactive Dashboard Development
10. Business Insights and Reporting

---

## 🧹 1. Data Cleaning

Data cleaning is performed to improve the quality and reliability of the dataset.

The following operations are included:

- Checking missing values.
- Calculating missing value percentages.
- Identifying duplicate records.
- Removing exact duplicate records where appropriate.
- Identifying invalid values.
- Investigating negative and zero quantities.
- Checking zero and negative unit prices.
- Handling inconsistent product descriptions.
- Validating data quality.

---

## 📊 2. Data Standardization

The dataset is standardized to maintain consistency.

Operations include:

- Standardizing column names.
- Removing unnecessary spaces.
- Standardizing text values.
- Converting InvoiceDate into datetime format.
- Converting Quantity into an appropriate numerical data type.
- Converting UnitPrice into a numerical data type.
- Handling CustomerID appropriately.
- Standardizing country names.

---

## 🔧 3. Data Transformation

The following transformations are performed where required:

- Extracting Year from InvoiceDate.
- Extracting Month from InvoiceDate.
- Extracting Day from InvoiceDate.
- Extracting Hour from InvoiceDate.
- Creating a Revenue column.
- Identifying cancelled invoices.
- Identifying product returns.
- Creating additional analytical columns.

**Revenue Calculation:**

Revenue = Quantity × UnitPrice

---

## 📈 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset and discover patterns.

The analysis includes:

- Country-wise sales analysis.
- Product-wise sales analysis.
- Monthly revenue analysis.
- Customer purchasing analysis.
- Quantity distribution.
- Invoice analysis.
- Sales performance analysis.

---

## 📉 5. Data Visualization

The following charts are used to understand sales performance:

| Chart | Purpose |
|---|---|
| Bar Chart | Top 10 countries by revenue |
| Pie Chart | Revenue contribution by country |
| Line Chart | Monthly revenue trends |
| Histogram | Quantity distribution |
| Scatter Plot | Relationship between quantity and unit price |
| Bar Chart | Top 10 best-selling products |
| Line Chart | Daily sales trends |
| Bar Chart | Monthly order count |

---

## 📊 6. Interactive Dashboard

The project includes a web-based interactive dashboard developed using Streamlit and Plotly.

### Dashboard Features

**Key Performance Indicators (KPIs)**

- Total Revenue
- Total Orders
- Total Customers
- Total Products
- Total Quantity Sold
- Average Order Value

**Interactive Filters**

- Country
- Date Range
- Product Description
- Invoice Number
- Year
- Month

**Interactive Visualizations**

- Country-wise revenue.
- Product performance.
- Monthly sales trends.
- Daily sales trends.
- Quantity distribution.
- Revenue contribution.

**Data Table**

- Display cleaned dataset.
- Search and filter records.
- Sort columns.
- Download filtered data as CSV.

---

## 📁 Project Structure

```text
OnlineRetail_Dashboard/
│
├── app.py
│
├── OnlineRetail_Cleaned.csv
│
├── requirements.txt
│
├── README.md
│
└── screenshots/
    └── dashboard.png
```

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd OnlineRetail_Dashboard
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 5: Open the Dashboard

Open the following URL in your browser:

```text
http://localhost:8501
```

Note: The local URL may use another port if the default port is occupied.

---

## 📦 Requirements

The project uses the following Python libraries:

```text
pandas
numpy
matplotlib
seaborn
plotly
streamlit
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 💡 Business Insights

The dashboard is designed to help identify:

- Countries generating the highest revenue.
- Best-performing products.
- Monthly and daily sales patterns.
- Customer purchasing behavior.
- Revenue contribution by country.
- Changes in sales performance.
- Potential product return patterns.

Actual findings should be generated from the cleaned dataset rather than assumed in advance.

---

## 🚀 Future Enhancements

- Sales forecasting using Machine Learning.
- Customer segmentation using RFM analysis.
- Product recommendation system.
- Advanced customer behavior analysis.
- Automated business insight generation.
- Cloud deployment of the dashboard.
- Real-time sales monitoring.

---

## 🎯 Project Outcome

This project demonstrates practical skills in data analysis, data preprocessing, data visualization, business intelligence, and interactive dashboard development.

It transforms raw online retail transaction data into meaningful business insights through Python-based data analysis and an interactive Streamlit dashboard.

---

## 👨‍💻 Author

**Harish**

Aspiring Data Analyst

**Skills Demonstrated:**
- Python
- Pandas
- NumPy
- Data Cleaning
- Data Manipulation
- Exploratory Data Analysis
- Data Visualization
- Streamlit
- Plotly
- Git & GitHub

---

## 📄 License

This project is intended for educational and portfolio purposes.

Dataset usage is subject to its original source license and terms.
