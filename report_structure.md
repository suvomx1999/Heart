# Report Structure

## Preliminary Pages

### BONAFIDE CERTIFICATE
This page should certify that the project titled "Heart Disease Prediction System using Machine Learning" was carried out during the 2025-2026 academic year under the guidance of the assigned faculty.

### DECLARATION
This section should declare that the analysis, model development, dashboard implementation, and report preparation were completed as original academic work for this project.

### ABSTRACT
This project predicts heart disease risk using the UCI Cleveland heart disease dataset. The workflow includes preprocessing, exploratory analysis, optimized model training, and a Streamlit dashboard for real-time prediction. Models include Logistic Regression, Random Forest, SVM, XGBoost, and an Ensemble Voting classifier. The best reported model is Ensemble (Voting) with Accuracy 0.842 and F1-Score 0.863, showing strong predictive performance for early risk screening.

### TABLE OF CONTENTS
Include all chapters and subsections in this file, with final page numbers after formatting the report.

### LIST OF FIGURES
Include generated figures from the project: target distribution, age distribution, cholesterol vs maximum heart rate, outlier boxplot, correlation heatmap, ROC curves, model comparison chart, and feature importance chart.

### LIST OF ACRONYMS AND ABBREVIATIONS
Use project-relevant abbreviations such as ML (Machine Learning), EDA (Exploratory Data Analysis), SVM (Support Vector Machine), ROC (Receiver Operating Characteristic), AUC (Area Under Curve), and IQR (Interquartile Range).

## Main Chapters and Subsections

### CHAPTER 1 INTRODUCTION
Heart disease is a major health risk, and early prediction can support faster intervention. This project builds a data-driven prediction system that combines interpretable analysis with optimized machine learning and an interactive dashboard.

#### 1.1 BACKGROUND OF THE PROBLEM
Traditional heart disease diagnosis may require multiple tests and specialist evaluation. A predictive model using routinely collected clinical attributes can assist preliminary screening and triage.

#### 1.2 IMPORTANCE OF DATA SCIENCE
Data science enables cleaning noisy clinical data, discovering feature relationships, and building predictive models that estimate disease likelihood from patient attributes.

#### 1.3 ОВЈЕСTIVES OF THE PROЈЕСТ
Project objectives are to perform EDA, build and optimize classification models, compare performance across metrics, extract important predictors, and provide a usable prediction interface through Streamlit.

### CHAPTER 2 DATASET DESCRIPTION
The project uses the Cleveland heart disease data saved as `heart_disease_uci.csv`.

#### 2.1 SOURCE OF DATASET
Source: UCI Machine Learning Repository (Cleveland Heart Disease dataset), used as an open dataset for academic modeling.

#### 2.2 NUMBER OF ROWS AND COLUMNS
Dataset size is 920 rows and 16 columns. This size is sufficient for classical machine learning baselines and model comparison, but still requires careful validation to avoid overfitting.

#### 2.3 FEATURE DESCRIPTION
Important features include age, chest pain type (`cp`), resting blood pressure (`trestbps`), cholesterol (`chol`), fasting blood sugar (`fbs`), resting ECG (`restecg`), maximum heart rate (`thalch`), exercise-induced angina (`exang`), ST depression (`oldpeak`), slope, number of major vessels (`ca`), and thalassemia (`thal`).

#### 2.4 DATA TYPES
The dataset mixes numerical and categorical-style variables. In project code, numerical columns are median-imputed and scaled, while categorical columns are most-frequent imputed and encoded (Label Encoding in dashboard flow, One-Hot Encoding in modeling pipeline).

### CHAPTER 3 METHODOLOGY
The methodology is implemented primarily in `generate_plots.py`, `improve_models.py`, and `dashboard.py`.

#### STEP 1: DATA ACQUISITION
Data is loaded from `heart_disease_uci.csv` into pandas. The target variable is derived from `num` as binary `target` where `num > 0` indicates disease presence.

#### STEP 2: DATA CLEANING & PREPARATION
Missing values are handled using median for numerical fields and mode/most-frequent for categorical fields. Preprocessing includes scaling with StandardScaler, categorical encoding, and train-test split with 80/20 ratio (`random_state=42`).

#### STEP 3: DATA WRANGLING
Feature-target setup excludes non-predictive columns (`id`, `num`, `target`, `dataset`) from input features. Pipelines are built with ColumnTransformer to process numerical and categorical columns consistently across models.

#### STEP 4: VISUALIZATION
The workflow generates EDA and evaluation visuals: count plots, histogram, scatter plot, boxplot, heatmap, ROC curves, model comparison bars, and feature importance bars.

#### SOURCE CODE
Core implementation files are `generate_plots.py` (visualization + optimized model evaluation), `improve_models.py` (GridSearchCV optimization), `dashboard.py` (interactive prediction app), and `heart_disease_prediction.ipynb` (original baseline notebook).

### CHAPTER 4 RESULTS AND DISCUSSION
Project results show strong and consistent classifier performance, with the ensemble model producing the highest balance between accuracy and F1-score.

#### 4.1 MERGED DATA
No external dataset merge is performed in the current codebase. Analysis uses a single prepared CSV file (`heart_disease_uci.csv`) with transformations applied inside preprocessing pipelines.

#### 4.2 CONFIRMED CASES TREND
In this project context, "confirmed cases" maps to positive target labels (`target = 1`). Distribution analysis from `target_distribution.png` shows class composition used for model training and evaluation.

#### 4.3 DEATH CASES TREND
Death-specific trend data is not present in this dataset. The project instead focuses on heart disease presence classification and risk probability estimation.

#### 4.4 COMBINED TREND ANALYSIS
Combined interpretation comes from feature interaction visuals and correlation analysis, especially relationships among cholesterol, maximum heart rate, and target class.

#### 4.5 DAILY CASES ANALYSIS
Daily time-series analysis is not applicable because the dataset is not date-indexed. Equivalent analysis in this project is cross-sectional distribution and outlier inspection across patient features.

#### 4.6 MOVING AVERAGE
Moving average is not directly applicable to this non-temporal dataset. Smoothing ideas are reflected through model generalization methods (cross-validation, regularization, and ensemble learning) rather than time-window statistics.

### CHAPTER 5 CONCLUSION
The project successfully delivers an end-to-end heart disease prediction system with EDA, optimized models, and an interactive dashboard. Ensemble (Voting) achieved the best reported performance (Accuracy 0.842, F1 0.863). Key predictors from feature importance include `thalch`, `oldpeak`, and `age`. Limitations include dataset size and static data scope; future work can include external clinical data integration, calibration, and prospective validation.

## Supplementary Pages

### REFERENCES
Recommended references for this project include the UCI dataset citation, Scikit-learn documentation, XGBoost paper/documentation, and core data science texts already reflected in `report.tex`.
