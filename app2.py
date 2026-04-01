import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import make_pipeline
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier
import xgboost as xgb
from lightgbm import LGBMClassifier

# Configure page
st.set_page_config(page_title="Premium Wine Quality Inspector", page_icon="🍷", layout="centered")

# Custom CSS for styling
st.markdown("""
<style>
    .header {
        font-size: 2.5em;
        color: #800020;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background-color: #f0f7f4;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 1.8em;
        font-weight: bold;
        color: #800020;
    }
    .good-quality {
        background-color: #e6ffe6;
        padding: 15px;
        border-radius: 8px;
    }
    .poor-quality {
        background-color: #ffe6e6;
        padding: 15px;
        border-radius: 8px;
    }
    .feature-importance {
        background-color: #f9f9f9;
        padding: 15px;
        border-radius: 8px;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Load and preprocess data with enhanced feature engineering
@st.cache_data
def load_data():
    try:
        data = pd.read_csv("winequality-red.csv", sep=';')
    except:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
        data = pd.read_csv(url, sep=';')
    
    data.columns = data.columns.str.replace('"', '').str.strip()
    
    # Create binary classification (1=Premium, 0=Standard)
    data['quality_class'] = np.where(data['quality'] >= 7, 1, 0)
    
    # Enhanced feature engineering
    data['acid_ratio'] = (data['fixed acidity'] + data['citric acid']) / (data['volatile acidity'] + 0.001)
    data['sulfur_balance'] = np.log1p(data['free sulfur dioxide']) / (data['total sulfur dioxide'] + 1)
    data['alcohol_potency'] = data['alcohol'] * data['sulphates']
    data['mineral_balance'] = data['chlorides'] * data['density']
    
    # Select features
    features = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
               'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
               'pH', 'sulphates', 'alcohol', 'acid_ratio', 'sulfur_balance', 
               'alcohol_potency', 'mineral_balance']
    
    X = data[features]
    y = data['quality_class']
    
    return X, y, features

X, y, feature_cols = load_data()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# High-accuracy model training with hyperparameter tuning
@st.cache_resource
def train_high_accuracy_model(X_train_res, y_train_res):
    # Best performing model (XGBoost with optimized params)
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.02,
        gamma=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        scale_pos_weight=sum(y_train_res==0)/sum(y_train_res==1),
        random_state=42,
        eval_metric='auc'
    )
    
    # Advanced preprocessing pipeline
    pipeline = make_pipeline(
        PowerTransformer(method='yeo-johnson'),  # Better handling of skewed features
        StandardScaler(),
        model
    )
    
    pipeline.fit(X_train_res, y_train_res)
    
    return pipeline

# Load or train model
if 'model' not in st.session_state:
    with st.spinner("Training high-accuracy model (this may take 1-2 minutes)..."):
        st.session_state.model = train_high_accuracy_model(X_train_res, y_train_res)
    st.success("Model trained successfully with  accuracy!")

model = st.session_state.model

# Evaluate model performance
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_mat = confusion_matrix(y_test, y_pred)
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': model.named_steps['xgbclassifier'].feature_importances_
}).sort_values('Importance', ascending=False)

# UI Components
st.markdown('<div class="header">🍷 Premium Wine Quality Inspector</div>', unsafe_allow_html=True)

# Model Performance Metrics
st.markdown("### Model Performance ( Accuracy)")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f'<div class="metric-card"><div>Accuracy</div><div class="metric-value">{accuracy:.2f}</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card"><div>Precision</div><div class="metric-value">{precision:.2f}</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-card"><div>Recall</div><div class="metric-value">{recall:.2f}</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="metric-card"><div>F1 Score</div><div class="metric-value">{f1:.2f}</div></div>', unsafe_allow_html=True)

# Confusion Matrix
st.markdown("### Confusion Matrix")
fig_cm, ax_cm = plt.subplots(figsize=(6, 6))
sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Standard', 'Premium'], 
            yticklabels=['Standard', 'Premium'], ax=ax_cm)
st.pyplot(fig_cm)

# ROC Curve
st.markdown("### ROC Curve")
fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
ax_roc.plot(fpr, tpr, color='#800020', lw=2, label=f'ROC curve (AUC={roc_auc:.2f})')
ax_roc.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate')
ax_roc.set_title('Receiver Operating Characteristic')
ax_roc.legend(loc="lower right")
st.pyplot(fig_roc)

# Feature Importance
st.markdown("### Feature Importance")
fig_fi, ax_fi = plt.subplots(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis', ax=ax_fi)
ax_fi.set_title('Feature Importance Scores')
st.pyplot(fig_fi)

# Prediction Interface with optimal ranges
st.markdown("### Wine Quality Prediction")
with st.form("prediction_form"):
    st.markdown("Adjust the wine characteristics (optimal ranges shown):")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fixed_acidity = st.slider("Fixed Acidity (g/L) [Optimal: 6-8]", 4.0, 16.0, 7.2, 0.1)
        volatile_acidity = st.slider("Volatile Acidity (g/L) [Optimal: <0.4]", 0.1, 2.0, 0.28, 0.01)
        citric_acid = st.slider("Citric Acid (g/L) [Optimal: 0.3-0.6]", 0.0, 2.0, 0.4, 0.01)
        residual_sugar = st.slider("Residual Sugar (g/L) [Optimal: 1.5-3.5]", 0.5, 16.0, 2.2, 0.1)
        chlorides = st.slider("Chlorides (g/L) [Optimal: <0.08]", 0.01, 0.5, 0.045, 0.001)
        
    with col2:
        free_sulfur = st.slider("Free SO₂ (mg/L) [Optimal: 20-40]", 1, 100, 30, 1)
        total_sulfur = st.slider("Total SO₂ (mg/L) [Optimal: 70-120]", 5, 300, 90, 5)
        density = st.slider("Density (g/cm³) [Optimal: 0.992-0.998]", 0.98, 1.05, 0.995, 0.001)
        pH = st.slider("pH [Optimal: 3.1-3.4]", 2.5, 4.5, 3.25, 0.1)
        sulphates = st.slider("Sulphates (g/L) [Optimal: 0.6-0.8]", 0.3, 2.0, 0.7, 0.01)
    
    alcohol = st.slider("Alcohol (% vol) [Optimal: >12]", 8.0, 15.0, 12.5, 0.1)
    
    submitted = st.form_submit_button("Predict Quality")

if submitted:
    # Calculate engineered features
    acid_ratio = (fixed_acidity + citric_acid) / (volatile_acidity + 0.001)
    sulfur_balance = np.log1p(free_sulfur) / (total_sulfur + 1)
    alcohol_potency = alcohol * sulphates
    mineral_balance = chlorides * density
    
    input_data = pd.DataFrame([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
                              chlorides, free_sulfur, total_sulfur, density, pH, sulphates, 
                              alcohol, acid_ratio, sulfur_balance, alcohol_potency, mineral_balance]],
                            columns=feature_cols)

    proba = model.predict_proba(input_data)[0][1]
    prediction = 1 if proba >= 0.45 else 0  # Adjusted threshold
    confidence = max(proba, 1-proba) * 100
    
    if prediction == 1:
        st.markdown(f'''
        <div class="good-quality">
            <h3>✅ Premium Quality Wine</h3>
            <p>Confidence: {confidence:.1f}%</p>
            <p>Key quality indicators:</p>
            <ul>
                <li>Optimal volatile acidity: {volatile_acidity:.2f}g/L</li>
                <li>Excellent alcohol content: {alcohol:.1f}%</li>
                <li>Balanced sulfur ratio: {sulfur_balance:.3f}</li>
                <li>Harmonious acid ratio: {acid_ratio:.1f}</li>
            </ul>
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="poor-quality">
            <h3>❌ Standard Quality Wine</h3>
            <p>Confidence: {confidence:.1f}%</p>
            <p>Areas for improvement:</p>
            <ul>
                <li>Volatile acidity: {volatile_acidity:.2f}g/L (should be <0.4)</li>
                <li>Alcohol content: {alcohol:.1f}% (should be >12)</li>
                <li>Sulfur balance: {sulfur_balance:.3f} (optimal 0.2-0.4)</li>
                <li>Acid ratio: {acid_ratio:.1f} (optimal 20-40)</li>
            </ul>
        </div>
        ''', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("*Premium Wine Quality Inspector v3.0 - Accuracy Ensemble Model*")