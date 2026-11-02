import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.pipeline import Pipeline

from data_utils import (load_train_validation_data, prepare_features)

train_data, validation_data = load_train_validation_data()

print("Train rows:", len(train_data))
print("Validation rows:", len(validation_data))

X_train, y_train = prepare_features(train_data)
X_validation, y_validation = prepare_features(validation_data)

print("X train shape:", X_train.shape)
print("y train shape:", y_train.shape)

print("X validation shape:", X_validation.shape)
print("y validation shape:", y_validation.shape)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_validation_scaled = scaler.transform(X_validation)

print(X_train_scaled.shape)
print(X_validation_scaled.shape)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
    verbose=1
)

print(model)

print("Training Logistic Regression...")
model.fit(X_train_scaled, y_train)
print("Training complete.")

model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)

baseline_pipeline = Pipeline([
    ("scaler", scaler),
    ("logistic", model)
])

joblib.dump(
    baseline_pipeline,
    model_dir / "logistic_baseline.joblib"
)

print("Baseline Logistic Regression saved successfully!")

y_pred = model.predict(X_validation_scaled)
y_prob = model.predict_proba(X_validation_scaled)[:, 1]

print(y_pred[:10])
print(y_prob[:10])

print("Predicted 0:", (y_pred == 0).sum())
print("Predicted 1:", (y_pred == 1).sum())

print("Lowest probability:", y_prob.min())
print("Highest probability:", y_prob.max())

print("Actual handover:", (y_validation == 1).sum())

cm = confusion_matrix(y_validation, y_pred)
print(cm)

average_precision = average_precision_score(y_validation, y_prob)
print("Average Precision:", average_precision)

precisions, recalls, thresholds = precision_recall_curve(
    y_validation,
    y_prob
)
print("Number of thresholds:", len(thresholds))
print("First 5 thresholds:", thresholds[:5])
print("Last 5 thresholds:", thresholds[-5:])

f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
print("F1 scores:", f1_scores)

best_index = np.argmax(f1_scores)

best_threshold = thresholds[best_index]

print("Best threshold:", best_threshold)
print("Best F1:", f1_scores[best_index])
print("Precision at best threshold:", precisions[best_index])
print("Recall at best threshold:", recalls[best_index])

y_pred_tuned = (y_prob >= best_threshold).astype(int)

cm_tuned = confusion_matrix(y_validation, y_pred_tuned)
print(cm)
print(cm_tuned)

print(
    "Tuned precision:", 
    precision_score(y_validation, y_pred_tuned)
)
print(
    "Tuned recall:", 
    recall_score(y_validation, y_pred_tuned)
)
print(
    "Tuned F1:", 
    f1_score(y_validation, y_pred_tuned)
)
print(
    "Default accuracy:",
    accuracy_score(y_validation, y_pred)
)
print(
    "Tuned accuracy:",
    accuracy_score(y_validation, y_pred_tuned)
)

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "coefficient": model.coef_[0]
})
feature_importance["abs_coefficient"] = (feature_importance["coefficient"].abs())
feature_importance = feature_importance.sort_values(
    "abs_coefficient",
    ascending=False
)
print(feature_importance.head(10))