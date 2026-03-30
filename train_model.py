import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/mental_health_dataset.csv")

# Clean Yes/No
df.replace({"Yes":1, "No":0}, inplace=True)

# Encoding
df["sleep_quality"] = df["sleep_quality"].map({"Poor":0,"Average":1,"Good":2})
df["diet_quality"] = df["diet_quality"].map({"Poor":0,"Average":1,"Good":2})
df["risk_level"] = df["risk_level"].map({"Low":0,"Medium":1,"High":2})

# Remove missing values
df.dropna(inplace=True)

# Features & target
X = df.drop("risk_level", axis=1)
y = df["risk_level"]

# Train/Test split (important for stability)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Better model
model = RandomForestClassifier(n_estimators=300, max_depth=15)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted",zero_division=1)
recall = recall_score(y_test, y_pred, average="weighted")

print("🔥 Model Accuracy:", accuracy)

# Save model
pickle.dump(model, open("model.pkl","wb"))

# Save metrics
metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall)
}
pickle.dump(metrics, open("metrics.pkl","wb"))

print("✅ Model saved successfully")
print("✅ Metrics saved successfully")

# -----------------------------
# 📊 Feature Importance Graph
# -----------------------------
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(8,5))
plt.barh(features, importances)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("📊 Feature importance saved")

# -----------------------------
# 📊 Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.close()

print("📊 Confusion matrix saved")