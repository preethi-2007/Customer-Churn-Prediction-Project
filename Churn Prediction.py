
# Block 1

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load dataset
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Remove unnecessary customer ID
df = df.drop('customerID', axis=1)

# Convert TotalCharges into numeric values
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'],
    errors='coerce'
)

# Fill missing TotalCharges values
df['TotalCharges'] = df['TotalCharges'].fillna(
    df['TotalCharges'].median()
)

# Convert Churn into 1 and 0
df['Churn'] = df['Churn'].map({
    'Yes': 1,
    'No': 0
})

# Check missing values
print("Missing values in each column:")
print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())

print("Dataset shape:", df.shape)


# Block 2
sns.set_style("whitegrid")

# Chart 1: Churn by Contract Type
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x='Contract', hue='Churn', palette='Set2')
plt.title('Customer Churn by Contract Type')
plt.savefig('churn_by_contract.png', bbox_inches='tight')
plt.show()

# Chart 2: Monthly Charges Distribution by Churn
plt.figure(figsize=(7, 4))
sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True, palette='Set1')
plt.title('Monthly Charges Distribution: Retained (0) vs Churned (1)')
plt.savefig('monthly_charges_churn.png', bbox_inches='tight')
plt.show()

# Block 3
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. One-hot encode categorical columns
df_encoded = pd.get_dummies(df, drop_first=True)

# 2. Separate features (X) and target (y)
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# 3. Split 80/20 using stratify=y to preserve the churn ratio in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Scale numeric features (helps Logistic Regression perform properly)

num_cols = [
    'tenure',
    'MonthlyCharges',
    'TotalCharges'
]

scaler = StandardScaler()

# Convert numerical columns to float before scaling
X_train[num_cols] = X_train[num_cols].astype(float)
X_test[num_cols] = X_test[num_cols].astype(float)

# Fit scaler on training data
X_train.loc[:, num_cols] = scaler.fit_transform(
    X_train[num_cols]
)

# Transform testing data
X_test.loc[:, num_cols] = scaler.transform(
    X_test[num_cols]
)

print("Numerical features scaled successfully!")


# Block 4
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_auc_score

# Model 1: Logistic Regression (Baseline)
log_model = LogisticRegression(max_iter=1000, random_state=42)
log_model.fit(X_train, y_train)
log_preds = log_model.predict(X_test)

# Model 2: Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

print("--- Logistic Regression ---")
print(f"Accuracy: {accuracy_score(y_test, log_preds):.2f}")
print(classification_report(y_test, log_preds))

print("--- Random Forest ---")
print(f"Accuracy: {accuracy_score(y_test, rf_preds):.2f}")
print(classification_report(y_test, rf_preds))
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)

# Logistic Regression
log_prob = log_model.predict_proba(X_test)[:, 1]

print("\nLogistic Regression ROC-AUC:",
      roc_auc_score(y_test, log_prob))

cm1 = confusion_matrix(y_test, log_preds)

ConfusionMatrixDisplay(
    confusion_matrix=cm1,
    display_labels=["No Churn", "Churn"]
).plot(cmap="Blues")

plt.title("Logistic Regression Confusion Matrix")
plt.show()


# Random Forest
rf_prob = rf_model.predict_proba(X_test)[:, 1]

print("\nRandom Forest ROC-AUC:",
      roc_auc_score(y_test, rf_prob))

cm2 = confusion_matrix(y_test, rf_preds)

ConfusionMatrixDisplay(
    confusion_matrix=cm2,
    display_labels=["No Churn", "Churn"]
).plot(cmap="Blues")

plt.title("Random Forest Confusion Matrix")
plt.show()
# Model Evaluation - Random Forest

print("\nRandom Forest Model Evaluation")

# Predict values
y_pred = rf_model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Display Confusion Matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

disp.plot(cmap="Blues")
plt.title("Random Forest - Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# ROC-AUC Score
y_prob = rf_model.predict_proba(X_test)[:, 1]

roc_score = roc_auc_score(y_test, y_prob)

print("\nROC-AUC Score:", roc_score)

#Block 5
# Get top 8 most important features from Random Forest
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top_features = importances.nlargest(8)

plt.figure(figsize=(8, 4))
top_features.sort_values().plot(kind='barh', color='teal')
plt.title('Top 8 Factors Driving Customer Churn')
plt.xlabel('Importance Score')
plt.savefig('feature_importance.png', bbox_inches='tight')
plt.show()

# Block 6
# Save Random Forest model
joblib.dump(rf_model, "churn_model.pkl")

# Save scaler
joblib.dump(scaler, "scaler.pkl")

# Save training feature names
joblib.dump(list(X.columns), "feature_columns.pkl")

print("Model saved successfully!")
print("Scaler saved successfully!")
print("Feature columns saved successfully!")
