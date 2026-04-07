import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def generate_all_plots():
    print("Loading and preprocessing data...")
    df = pd.read_csv('heart_disease_uci.csv')
    df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
    
    # Prepare features and target
    X = df.drop(['id', 'num', 'target', 'dataset'], axis=1)
    y = df['target']
    
    # Define categorical and numerical columns
    categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
    numerical_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
    
    # --- EDA Plots (using raw/imputed data for visualization) ---
    df_plot = df.copy()
    for col in df_plot.columns:
        if df_plot[col].dtype == 'object':
            df_plot[col] = df_plot[col].fillna(df_plot[col].mode()[0])
        else:
            df_plot[col] = df_plot[col].fillna(df_plot[col].median())

    # 1. Target Distribution
    print("Generating target_distribution.png...")
    plt.figure(figsize=(8, 6))
    sns.countplot(x='target', data=df_plot, palette='viridis')
    plt.title('Distribution of Heart Disease Presence')
    plt.xlabel('Heart Disease (0: No, 1: Yes)')
    plt.ylabel('Count')
    plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Age Distribution
    print("Generating age_distribution.png...")
    plt.figure(figsize=(8, 6))
    sns.histplot(df_plot['age'], kde=True, color='blue')
    plt.title('Patient Age Distribution')
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.savefig('age_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Cholesterol vs Max Heart Rate
    print("Generating chol_vs_thalch.png...")
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='chol', y='thalch', hue='target', data=df_plot, palette='coolwarm')
    plt.title('Cholesterol vs Max Heart Rate achieved (thalch)')
    plt.xlabel('Serum Cholesterol (mg/dl)')
    plt.ylabel('Max Heart Rate')
    plt.savefig('chol_vs_thalch.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Outliers Boxplot
    print("Generating outliers_boxplot.png...")
    plt.figure(figsize=(10, 6))
    key_cols_plot = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
    sns.boxplot(data=df_plot[key_cols_plot])
    plt.title('Outliers in Key Numerical Columns')
    plt.savefig('outliers_boxplot.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 5. Correlation Heatmap
    print("Generating correlation_heatmap.png...")
    plt.figure(figsize=(12, 10))
    numeric_df = df_plot.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap of Physiological Features')
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

    # --- Advanced Model Building & Evaluation ---

    # Preprocessing pipeline
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize models with optimized parameters found previously
    models = {
        'Logistic Regression': LogisticRegression(C=0.1, random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=200, min_samples_split=5, random_state=42),
        'SVM': SVC(C=1, kernel='rbf', probability=True, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.01, max_depth=3, random_state=42, eval_metric='logloss')
    }

    # Add an Ensemble (Voting Classifier)
    ensemble = VotingClassifier(
        estimators=[
            ('rf', models['Random Forest']),
            ('xgb', models['XGBoost']),
            ('svc', models['SVM'])
        ],
        voting='soft'
    )
    models['Ensemble (Voting)'] = ensemble

    trained_models = {}
    metrics = []
    
    plt.figure(figsize=(10, 8)) # For ROC Curves
    
    for name, model in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        metrics.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        trained_models[name] = pipeline
        
        # ROC Curve data
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

    # 6. ROC Curves
    print("Generating roc_curves.png...")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for Optimized Classifiers')
    plt.legend(loc="lower right")
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 7. Model Comparison Bar Chart
    print("Generating model_comparison.png...")
    metrics_df = pd.DataFrame(metrics)
    metrics_melted = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Metric', y='Score', hue='Model', data=metrics_melted)
    plt.title('Model Performance Comparison (Optimized)')
    plt.ylim(0, 1.1)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 8. Feature Importance (from the best base model - Random Forest)
    print("Generating feature_importance.png...")
    # Extract feature importance through the pipeline
    rf_pipeline = trained_models['Random Forest']
    rf_model = rf_pipeline.named_steps['classifier']
    
    # Get feature names after one-hot encoding
    cat_feature_names = rf_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_cols)
    all_feature_names = numerical_cols + list(cat_feature_names)
    
    importances = rf_model.feature_importances_
    fi_df = pd.DataFrame({'Feature': all_feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=fi_df.head(15), palette='magma') # Top 15
    plt.title('Top 15 Feature Importances (Optimized Random Forest)')
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\nOptimized Model Metrics:")
    print(metrics_df.sort_values(by='F1-Score', ascending=False))
    print("\nAll plots have been generated and saved successfully!")

if __name__ == "__main__":
    generate_all_plots()
