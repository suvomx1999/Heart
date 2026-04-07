# Heart Disease Prediction System

A comprehensive Data Science project to predict heart disease risk using the Cleveland Heart Disease dataset. This project includes a data analysis pipeline, machine learning models, an interactive dashboard, and a professional report.

## 🚀 Project Overview

The system uses clinical parameters (age, cholesterol, blood pressure, etc.) to assess the probability of heart disease. It employs an Ensemble (Voting) Classifier to provide high-accuracy predictions and risk assessments.

## 📂 Project Structure

- `heart_disease_prediction.ipynb`: Original Jupyter Notebook with full EDA and model baseline.
- `dashboard.py`: Interactive Streamlit dashboard for real-time risk assessment.
- `generate_plots.py`: Standalone script to generate and save all visualizations for the report.
- `improve_models.py`: Script for hyperparameter optimization and ensemble building.
- `report.tex`: LaTeX source for the project report (strictly following academic guidelines).
- `heart_disease_uci.csv`: The Cleveland Heart Disease dataset.

## 🛠️ Features

- **Interactive Dashboard**: Real-time prediction with user-adjustable clinical parameters.
- **Advanced Modeling**: Optimized XGBoost, Random Forest, and SVM models combined into a Voting Classifier.
- **Risk Scoring**: Converts probabilities into a 0-100% score with categorized risk levels (Low, Moderate, High).
- **Comprehensive EDA**: Visualizations for age distribution, correlation heatmaps, outliers, and feature importance.

## ⚙️ Installation & Usage

### 1. Requirements
Ensure you have Python 3.9+ installed. Install the necessary libraries:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit
```

### 2. Run the Dashboard
To start the interactive dashboard:
```bash
streamlit run dashboard.py
```

### 3. Generate Report Visuals
To refresh all figures for the LaTeX report:
```bash
python generate_plots.py
```

## 📊 Model Performance

| Model | Accuracy | F1-Score |
| :--- | :--- | :--- |
| **Ensemble (Voting)** | **0.842** | **0.863** |
| SVM | 0.837 | 0.858 |
| Random Forest | 0.837 | 0.857 |
| XGBoost | 0.837 | 0.857 |

## 📝 Academic Guidelines Followed
- **Font**: Times New Roman, 12pt
- **Spacing**: 1.5 line spacing
- **Margins**: 1 inch
- **References**: IEEE Format
