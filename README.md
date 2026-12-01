# 🛍️ Retail Sales Analytics

An end-to-end **Retail Sales Analytics** project built using **Python, Machine Learning, and Power BI** to transform raw retail transaction data into meaningful business insights through data analysis, predictive modeling, and interactive dashboards.

---

## 📌 Project Overview

This project demonstrates the complete data analytics workflow, including:

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Advanced Business Analysis
- Feature Engineering
- Machine Learning (Sales & Profit Prediction)
- Interactive Power BI Dashboards
- Version Control using Git & GitHub

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Power BI Desktop
- Git
- GitHub

---

## 📂 Project Structure

```
retail-sales-analytics/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_advanced_business_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_customer_segmentation.ipynb
│   └── 06_machine_learning.ipynb
│
├── models/
│   ├── sales_prediction_model.pkl
│   └── profit_prediction_model.pkl
│
├── dashboard/
│   ├── Retail_Sales_Analytics.pbix
│   └── screenshots/
│
├── reports/
├── src/
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 📊 Power BI Dashboards

- Executive Dashboard
- Sales Dashboard
- Customer Dashboard
- Product Dashboard

---

## 🤖 Machine Learning

Developed predictive models for:

- Sales Prediction
- Profit Prediction

Models were trained using **Scikit-learn** and saved as reusable `.pkl` files.

---

## 📈 Key Features

- Data Cleaning
- Exploratory Data Analysis
- Business Insights
- Feature Engineering
- Predictive Analytics
- Interactive Dashboards
- Git Version Control

---

## 🚀 Future Improvements

- Deploy dashboards to Power BI Service
- Build a Streamlit web application *(Implemented in `app.py`)*
- Improve prediction accuracy using advanced algorithms
- Connect to live retail databases

---

## 🌐 Deploying on Render

This repository includes a Streamlit web app (`app.py`), production dependencies (`requirements.txt`), and a Render Blueprint (`render.yaml`).

### Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy to Render

1. Push your changes to GitHub.
2. Go to [Render Dashboard](https://dashboard.render.com/) -> **New +** -> **Blueprint** (or **Web Service**).
3. Connect `hemanth018-cell/retail-sales-analytics`.
4. If using **Blueprint**, Render reads `render.yaml` automatically. If creating a **Web Service** manually, use:
   - **Runtime**: Python 3
   - **Build Command**: `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - **Health Check Path**: `/_stcore/health`

---

## 👨‍💻 Author

**Hemanth Chinta**

If you found this project useful, feel free to ⭐ the repository.
