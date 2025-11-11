# fraud_detection.py
# Author: Vishnu Prakash
# Project: Credit Card Fraud Detection using Machine Learning

# ------------------- IMPORT LIBRARIES -------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib

# ------------------- LOAD DATASET -------------------
print("📂 Loading dataset...")
data = pd.read_csv("Credit Card Fraud Detection/creditcard.csv")
print("✅ Dataset loaded successfully!")
print("Shape:", data.shape)
print(data.head())

# ------------------- CHECK FOR MISSING VALUES -------------------
print("\n🔍 Checking for missing values...")
print(data.isnull().sum().sum(), "missing values found.")

# ------------------- CLASS DISTRIBUTION -------------------
print("\n📊 Class distribution:")
print(data['Class'].value_counts())

sns.countplot(x='Class', data=data)
plt.title("Fraud (1) vs Non-Fraud (0)")
plt.show()

# ------------------- PREPROCESSING -------------------
X = data.drop('Class', axis=1)
y = data['Class']

# Scale Amount column only
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------- HANDLE CLASS IMBALANCE -------------------
print("\n⚖️ Balancing dataset using SMOTE...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("After balancing:", np.bincount(y_train_res))

# ------------------- TRAIN MODEL -------------------
print("\n🤖 Training model (Random Forest)...")
model = RandomForestClassifier(n_estimators=100, random_state=42, verbose=2, n_jobs=-1)
model.fit(X_train_res, y_train_res)
print("✅ Model training complete!")

# ------------------- EVALUATE MODEL -------------------
print("\n📈 Evaluating model...")
y_pred = model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Accuracy:", accuracy_score(y_test, y_pred))

# Visualize confusion matrix
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=["Legit", "Fraud"]).plot()
plt.title("Confusion Matrix - Fraud Detection")
plt.show()

# ------------------- SAVE MODEL -------------------
joblib.dump(model, "fraud_detector.pkl")
print("\n💾 Model saved as fraud_detector.pkl")
