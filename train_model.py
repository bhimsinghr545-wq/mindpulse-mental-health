import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Set seed for reproducibility
np.random.seed(42)

def generate_synthetic_dataset(num_samples=1200):
    print(f"Generating {num_samples} realistic survey samples...")
    
    genders = np.random.choice(['Male', 'Female', 'Non-Binary/Other'], size=num_samples, p=[0.58, 0.38, 0.04])
    ages = np.random.randint(18, 65, size=num_samples)
    
    family_history = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.38, 0.62])
    work_interfere = np.random.choice(['Never', 'Rarely', 'Sometimes', 'Often'], size=num_samples, p=[0.18, 0.27, 0.40, 0.15])
    no_employees = np.random.choice(['1-5', '6-25', '26-100', '100-500', '500-1000', '1000+'], size=num_samples, p=[0.15, 0.25, 0.30, 0.15, 0.08, 0.07])
    remote_work = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.42, 0.58])
    tech_company = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.75, 0.25])
    
    benefits = np.random.choice(['Yes', 'No', "Don't know"], size=num_samples, p=[0.48, 0.32, 0.20])
    care_options = np.random.choice(['Yes', 'No', 'Not sure'], size=num_samples, p=[0.40, 0.38, 0.22])
    wellness_program = np.random.choice(['Yes', 'No', "Don't know"], size=num_samples, p=[0.25, 0.58, 0.17])
    seek_help = np.random.choice(['Yes', 'No', "Don't know"], size=num_samples, p=[0.22, 0.52, 0.26])
    anonymity = np.random.choice(['Yes', 'No', "Don't know"], size=num_samples, p=[0.35, 0.15, 0.50])
    leave = np.random.choice(['Very easy', 'Somewhat easy', 'Somewhat difficult', 'Very difficult', "Don't know"], size=num_samples, p=[0.22, 0.35, 0.20, 0.11, 0.12])
    
    mental_vs_physical = np.random.choice(['Yes', 'No', "Don't know"], size=num_samples, p=[0.28, 0.38, 0.34])
    obs_consequence = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.16, 0.84])
    
    sleep_hours = np.round(np.random.normal(6.8, 1.3, size=num_samples), 1)
    sleep_hours = np.clip(sleep_hours, 3.0, 11.0)
    
    stress_level = np.random.randint(1, 11, size=num_samples)
    physical_activity = np.random.choice(['Low', 'Moderate', 'High'], size=num_samples, p=[0.45, 0.40, 0.15])

    # Target Logic based on weighted risk parameters
    treatment_prob = []
    risk_scores = []
    
    for i in range(num_samples):
        score = 0
        if family_history[i] == 'Yes': score += 2.5
        if work_interfere[i] == 'Often': score += 4.0
        elif work_interfere[i] == 'Sometimes': score += 2.5
        elif work_interfere[i] == 'Rarely': score += 1.0
        
        if stress_level[i] >= 8: score += 3.0
        elif stress_level[i] >= 5: score += 1.5
        
        if sleep_hours[i] < 6.0: score += 2.0
        
        if obs_consequence[i] == 'Yes': score += 1.5
        if care_options[i] == 'Yes': score += 1.0
        if seek_help[i] == 'No': score += 0.8
        if physical_activity[i] == 'Low': score += 1.0
        
        # Sigmoid to convert score into probability of seeking treatment
        prob = 1 / (1 + np.exp(-(score - 6.5)))
        treatment_prob.append(prob)
        
        # Categorize treatment need (1 = Seeking/Needs Treatment, 0 = Not Seeking)
        treatment = 1 if prob >= 0.50 else 0
        risk_scores.append(treatment)

    df = pd.DataFrame({
        'Age': ages,
        'Gender': genders,
        'family_history': family_history,
        'work_interfere': work_interfere,
        'no_employees': no_employees,
        'remote_work': remote_work,
        'tech_company': tech_company,
        'benefits': benefits,
        'care_options': care_options,
        'wellness_program': wellness_program,
        'seek_help': seek_help,
        'anonymity': anonymity,
        'leave': leave,
        'mental_vs_physical': mental_vs_physical,
        'obs_consequence': obs_consequence,
        'sleep_hours': sleep_hours,
        'stress_level': stress_level,
        'physical_activity': physical_activity,
        'treatment': risk_scores
    })
    
    return df

def train_and_save():
    csv_path = 'mental_health_survey.csv'
    df = generate_synthetic_dataset(1200)
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to {csv_path}")

    # Feature Engineering & Label Encoding
    feature_cols = [
        'Age', 'Gender', 'family_history', 'work_interfere', 'no_employees',
        'remote_work', 'tech_company', 'benefits', 'care_options', 'wellness_program',
        'seek_help', 'anonymity', 'leave', 'mental_vs_physical', 'obs_consequence',
        'sleep_hours', 'stress_level', 'physical_activity'
    ]
    
    encoders = {}
    X = df[feature_cols].copy()
    y = df['treatment']

    categorical_cols = X.select_dtypes(include=['object']).columns

    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 1. Train Logistic Regression
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_acc = accuracy_score(y_test, lr_pred)
    lr_prec = precision_score(y_test, lr_pred, zero_division=0)
    lr_rec = recall_score(y_test, lr_pred, zero_division=0)
    lr_f1 = f1_score(y_test, lr_pred, zero_division=0)

    # 2. Train Decision Tree
    dt_model = DecisionTreeClassifier(max_depth=6, random_state=42)
    dt_model.fit(X_train_scaled, y_train)
    dt_pred = dt_model.predict(X_test_scaled)
    dt_acc = accuracy_score(y_test, dt_pred)
    dt_prec = precision_score(y_test, dt_pred, zero_division=0)
    dt_rec = recall_score(y_test, dt_pred, zero_division=0)
    dt_f1 = f1_score(y_test, dt_pred, zero_division=0)

    # 3. Train Random Forest Classifier (Primary Production Model)
    rf_model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_prec = precision_score(y_test, rf_pred, zero_division=0)
    rf_rec = recall_score(y_test, rf_pred, zero_division=0)
    rf_f1 = f1_score(y_test, rf_pred, zero_division=0)

    print("Model Training Completed!")
    print(f"Random Forest - Accuracy: {rf_acc*100:.2f}%, Precision: {rf_prec*100:.2f}%, Recall: {rf_rec*100:.2f}%, F1: {rf_f1:.4f}")
    print(f"Decision Tree - Accuracy: {dt_acc*100:.2f}%, Precision: {dt_prec*100:.2f}%, Recall: {dt_rec*100:.2f}%, F1: {dt_f1:.4f}")
    print(f"Logistic Reg  - Accuracy: {lr_acc*100:.2f}%, Precision: {lr_prec*100:.2f}%, Recall: {lr_rec*100:.2f}%, F1: {lr_f1:.4f}")

    # Feature Importance (from Random Forest)
    importances = rf_model.feature_importances_
    feat_imp = pd.DataFrame({'feature': feature_cols, 'importance': importances}).sort_values('importance', ascending=False)
    print("\nTop 10 Feature Importances:\n", feat_imp.head(10))

    comparison_metrics = {
        'Logistic Regression': {
            'accuracy': float(lr_acc),
            'precision': float(lr_prec),
            'recall': float(lr_rec),
            'f1_score': float(lr_f1)
        },
        'Decision Tree': {
            'accuracy': float(dt_acc),
            'precision': float(dt_prec),
            'recall': float(dt_rec),
            'f1_score': float(dt_f1)
        },
        'Random Forest': {
            'accuracy': float(rf_acc),
            'precision': float(rf_prec),
            'recall': float(rf_rec),
            'f1_score': float(rf_f1)
        }
    }

    # Save Pipeline artifacts dictionary into model.pkl
    model_payload = {
        'model': rf_model,
        'encoders': encoders,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'metrics': {
            'accuracy': float(rf_acc),
            'precision': float(rf_prec),
            'recall': float(rf_rec),
            'f1_score': float(rf_f1),
            'feature_importance': feat_imp.to_dict(orient='records')
        },
        'comparison_metrics': comparison_metrics
    }

    joblib.dump(model_payload, 'model.pkl')
    print("Successfully saved model artifacts to model.pkl")

if __name__ == '__main__':
    train_and_save()

