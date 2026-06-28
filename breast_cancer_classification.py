"""
Breast Cancer Classification using Machine Learning
------------------------------------------------------
Classifies tumors as malignant or benign using the Wisconsin Breast
Cancer dataset (scikit-learn). Compares Logistic Regression and
Random Forest classifiers, with full EDA, preprocessing, evaluation
(accuracy, precision, recall, F1, confusion matrix) and feature
importance analysis.

Author: Harish Ojha
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------------------------
# 1. Load dataset
# -----------------------------------------------------------------
data = load_breast_cancer(as_frame=True)
df = data.frame
df.rename(columns={"target": "diagnosis"}, inplace=True)
# diagnosis: 0 = malignant, 1 = benign

print("Dataset shape:", df.shape)
print(df["diagnosis"].value_counts().rename({0: "malignant", 1: "benign"}))

X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

# -----------------------------------------------------------------
# 2. EDA - class balance + correlation of top features
# -----------------------------------------------------------------
plt.figure(figsize=(5, 4))
sns.countplot(x=y.map({0: "malignant", 1: "benign"}), palette=["#C0392B", "#1F4E79"])
plt.title("Diagnosis Class Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"), dpi=120)
plt.close()

top_corr_features = X.corrwith(y).abs().sort_values(ascending=False).head(10).index
plt.figure(figsize=(7, 6))
sns.heatmap(df[list(top_corr_features) + ["diagnosis"]].corr(), annot=True,
            fmt=".2f", cmap="Blues")
plt.title("Top 10 Features Correlated with Diagnosis")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "correlation_heatmap.png"), dpi=120)
plt.close()

# -----------------------------------------------------------------
# 3. Train/test split + scaling
# -----------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------------------------------
# 4. Train models
# -----------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

print("\nModel Evaluation:")
metrics_rows = []
roc_data = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)
        proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    metrics_rows.append([name, acc, prec, rec, f1])

    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_data[name] = (fpr, tpr, auc(fpr, tpr))

    print(f"\n{name}")
    print(f"  Accuracy: {acc:.3f}  Precision: {prec:.3f}  Recall: {rec:.3f}  F1: {f1:.3f}")
    print(classification_report(y_test, pred, target_names=["malignant", "benign"]))

    if name == "Random Forest":
        cm = confusion_matrix(y_test, pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["malignant", "benign"],
                    yticklabels=["malignant", "benign"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Random Forest - Confusion Matrix")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=120)
        plt.close()

        importances = pd.Series(model.feature_importances_, index=X.columns)
        importances = importances.sort_values(ascending=False).head(10)
        plt.figure(figsize=(6, 4))
        importances.sort_values().plot(kind="barh", color="#1F4E79")
        plt.title("Top 10 Feature Importances (Random Forest)")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "feature_importance.png"), dpi=120)
        plt.close()

metrics_df = pd.DataFrame(metrics_rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
metrics_df.to_csv(os.path.join(OUT_DIR, "model_metrics.csv"), index=False)
print("\n", metrics_df)

# ROC curve comparison
plt.figure(figsize=(6, 5))
for name, (fpr, tpr, roc_auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", linewidth=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "roc_curve.png"), dpi=120)
plt.close()

print(f"\nPlots and metrics saved in: {OUT_DIR}")
