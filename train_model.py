
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Cancer.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

# 2. Clean dataset
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
df = df.dropna(subset=["diagnosis"])

# 3. Separate features and target
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

print("\nDiagnosis distribution:")
print(y.value_counts())

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 5. Create ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

# 6. Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 7. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, list(model.classes_).index("M")]

# 8. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score((y_test == "M").astype(int), y_prob)

print("\nModel Evaluation")
print("-------------------------")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"ROC-AUC Score: {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=["B", "M"])

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign (B)", "Malignant (M)"],
    yticklabels=["Benign (B)", "Malignant (M)"]
)
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
plt.close()

# 10. ROC curve
fpr, tpr, thresholds = roc_curve(
    (y_test == "M").astype(int),
    y_prob
)

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png")
plt.close()

# 11. Diagnosis distribution chart
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="diagnosis")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Patients")
plt.title("Benign vs Malignant Cases")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "diagnosis_distribution.png")
plt.close()

# 12. Save trained model
joblib.dump(model, MODEL_DIR / "cancer_model.pkl")

print("\nModel saved successfully!")
print("Model location:", MODEL_DIR / "cancer_model.pkl")

print("\nCharts saved in:", OUTPUT_DIR)
print("\nProject training process completed!")
