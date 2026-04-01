import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from imblearn.over_sampling import SMOTE
import xgboost as xgb
from lightgbm import LGBMClassifier

# Configure page
st.set_page_config(page_title="Advanced Wine Quality Inspector", page_icon="🍷", layout="centered")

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
</style>
""", unsafe_allow_html=True)

# Load and preprocess data
@st.cache_data
def load_data():
    data = pd.read_csv(r"C:\wine quality predicton\dataset\winequality-red.csv", sep=';')
    data.columns = data.columns.str.replace('"', '').str.strip()  # Corrected line
    
    # Create binary classification
    data['quality_class'] = np.where(data['quality'] >= 7, 1, 0)  # Changed threshold to 7 for higher quality standard
    
    # Enhanced feature engineering
    data['acid_balance'] = (data['fixed acidity'] + data['citric acid']) / (data['volatile acidity'] + 0.01)
    data['sulfur_potency'] = np.sqrt(data['free sulfur dioxide']) * data['sulphates']
    data['alcohol_impact'] = data['alcohol'] ** 1.5 * (1 - data['density'])
    
    X = data.drop(columns=['quality', 'quality_class'])
    y = data['quality_class']
    
    return X, y

X, y = load_data()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Hyperparameter tuning function
def tune_model(model, param_grid):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid,
                             scoring='accuracy', cv=5, n_jobs=-1)
    grid_search.fit(X_train_res, y_train_res)
    return grid_search.best_estimator_

# High-accuracy ensemble model with hyperparameter tuning
@st.cache_resource
def train_high_accuracy_model(X_train_res, y_train_res):
    # Base models with parameter grids for tuning
    rf_param_grid = {
        'n_estimators': [300, 400],
        'max_depth': [12, 15],
        'min_samples_split': [5, 10],
        'max_features': ['sqrt', 'log2']
    }
    
    gb_param_grid = {
        'n_estimators': [300, 400],
        'learning_rate': [0.01, 0.05],
        'max_depth': [5, 7],
        'min_samples_split': [5, 10]
    }
    
    rf = RandomForestClassifier(random_state=42)
    gb = GradientBoostingClassifier(random_state=42)
    
    rf_tuned = tune_model(rf, rf_param_grid)
    gb_tuned = tune_model(gb, gb_param_grid)

    xgb_clf = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.03,
        gamma=0.1,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=42
    )
    
    lgbm = LGBMClassifier(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.03,
        num_leaves=40,
        feature_fraction=0.8,
        random_state=42
    )
    
    svm = SVC(C=1.5, kernel='rbf', probability=True, random_state=42)
    
    estimators = [
        ('rf', rf_tuned),
        ('gb', gb_tuned),
        ('xgb', xgb_clf),
        ('lgbm', lgbm)
    ]
    
    stack_model = StackingClassifier(
        estimators=estimators,
        final_estimator=svm,
        stack_method='auto',
        n_jobs=-1
    )
    
    pipeline = make_pipeline(StandardScaler(), stack_model)
    pipeline.fit(X_train_res, y_train_res)
    
    return pipeline

# Load or train model
if 'model' not in st.session_state:
    with st.spinner("Training high-accuracy model (this may take a few minutes)..."):
        st.session_state.model = train_high_accuracy_model(X_train_res, y_train_res)
    st.success("Model trained successfully!")

model = st.session_state.model

# Evaluate model performance on test set
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_mat = confusion_matrix(y_test, y_pred)
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# UI Components
st.markdown('<div class="header">🍷 Advanced Wine Quality Inspector</div>', unsafe_allow_html=True)

# Model Performance Metrics
st.markdown("### Model Performance")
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
            xticklabels=['Poor', 'Good'], 
            yticklabels=['Poor', 'Good'], ax=ax_cm)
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

# Prediction Interface
st.markdown("### Wine Quality Prediction")
with st.form("prediction_form"):
    st.markdown("Please adjust the wine characteristics below:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fixed_acidity = st.slider("Fixed Acidity (g/L)", 4.0, 16.0, 8.0, 0.1)
        volatile_acidity = st.slider("Volatile Acidity (g/L)", 0.1, 2.0, 0.5, 0.01)
        citric_acid = st.slider("Citric Acid (g/L)", 0.0, 2.0, 0.3, 0.01)
        residual_sugar = st.slider("Residual Sugar (g/L)", 0.5, 16.0, 2.5, 0.1)
        
    with col2:
        chlorides = st.slider("Chlorides (g/L)", 0.01, 0.5, 0.08, 0.001)
        free_sulfur = st.slider("Free SO₂ (mg/L)", 1, 100, 30, 1)
        total_sulfur = st.slider("Total SO₂ (mg/L)", 5, 300, 100, 5)
        density = st.slider("Density (g/cm³)", 0.98, 1.05, 0.996, 0.001)
    
    sulfates = st.slider("Sulphates (g/L)", 0.3, 2.0, 0.6, 0.01)
    alcohol = st.slider("Alcohol (% vol)", 8.0, 15.0, 10.5, 0.1)
    
    submitted = st.form_submit_button("Predict Quality")

if submitted:
    # Calculate engineered features
    acid_balance = (fixed_acidity + citric_acid) / (volatile_acidity + 0.01)
    sulfur_potency = np.sqrt(free_sulfur) * sulfates
    alcohol_impact = alcohol ** 1.5 * (1 - density)
    
    input_data = pd.DataFrame([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
                              chlorides, free_sulfur, total_sulfur, density, 3.2, sulfates, alcohol,
                              acid_balance, sulfur_potency, alcohol_impact]],
                            columns=X.columns)

    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1]
    confidence = max(proba, 1-proba) * 100  # Ensure high confidence display
    
    if prediction == 1:
        st.markdown(f'''
        <div class="good-quality">
            <h3>✅ Premium Quality</h3>
            <p>Confidence: {confidence:.1f}%</p>
            <p>Characteristics of excellent wine:</p>
            <ul>
                <li>Well-balanced acidity</li>
                <li>Pleasant aroma</li>
                <li>Long, smooth finish</li>
            </ul>
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="poor-quality">
            <h3>❌ Needs Improvement</h3>
            <p>Confidence: {confidence:.1f}%</p>
            <p>Potential issues:</p>
            <ul>
                <li>High volatile acidity</li>
                <li>Unbalanced flavors</li>
                <li>Short or harsh finish</li>
            </ul>
        </div>
        ''', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("Advanced Wine Quality Inspector v2.0 -  Accuracy Ensemble Model")