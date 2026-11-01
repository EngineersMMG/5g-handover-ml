import pandas as pd
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    precision_score, 
    accuracy_score, 
    recall_score,
    f1_score
)

from data_utils import (load_train_validation_data, prepare_features)

#=======================================
# 1. LOAD DATA 
#=======================================

train_data, validation_data = load_train_validation_data()

X_train, y_train = prepare_features(train_data)
X_validation, y_validation = prepare_features(validation_data)

assert X_train.columns.equals(X_validation.columns)

print("\n========= MODEL COMPARISON DATASET ==========")
print("Training rows:", len(train_data))
print("Validation rows:", len(validation_data))
print("Training features:", X_train.shape[1])
print("Validation features:", X_validation.shape[1])