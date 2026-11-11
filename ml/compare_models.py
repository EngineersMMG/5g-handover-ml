
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
)

from xgboost import XGBClassifier

from data_utils import (
    load_train_validation_data,
    prepare_features,
)

from evaluation_utils import evaluate_event_warnings


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

MODEL_DIR = Path("models")

OPERATING_THRESHOLDS = {
    "Logistic Regression": 0.3488768841102318,
    "Random Forest": 0.684,
    "XGBoost": 0.79400104,
}


# ============================================================
# 2. EVENT-BY-EVENT HANDOVER COMPARISON
# ============================================================

def compare_individual_handovers(
    validation_data,
    model_probabilities,
    comparison_df,
):

    evaluation_data = validation_data[
        ["run_id", "time_s", "handover_event"]
    ].copy()

    model_names = list(model_probabilities.keys())
    prediction_columns = {}

    for i, model_name in enumerate(model_names):

        column = f"model_{i}_prediction"
        prediction_columns[model_name] = column

        threshold = OPERATING_THRESHOLDS[model_name]

        evaluation_data[column] = (
            np.asarray(model_probabilities[model_name])
            >= threshold
        ).astype(int)

    event_results = []

    for run_id, run_data in evaluation_data.groupby("run_id"):

        run_data = run_data.sort_values("time_s")

        handover_times = run_data.loc[
            run_data["handover_event"] == 1,
            "time_s"
        ].to_numpy()

        for handover_time in handover_times:

            prior_window = run_data.loc[
                (run_data["time_s"] >= handover_time - 1.0)
                &
                (run_data["time_s"] < handover_time)
            ]

            result = {
                "run_id": run_id,
                "handover_time": handover_time,
            }

            for model_name in model_names:

                column = prediction_columns[model_name]

                result[model_name] = bool(
                    (prior_window[column] == 1).any()
                )

            event_results.append(result)

    event_comparison_df = pd.DataFrame(
        event_results,
        columns=[
            "run_id",
            "handover_time",
            *model_names
        ]
    )

    # Ensure detection columns contain Boolean values.
    for model_name in model_names:

        event_comparison_df[model_name] = (
            event_comparison_df[model_name].astype(bool)
        )

    total_events = len(event_comparison_df)

    assert total_events == int(
        validation_data["handover_event"].sum()
    )

    print("\n===== INDIVIDUAL HANDOVER COMPARISON =====")
    print("Total handovers:", total_events)

    comparison_lookup = comparison_df.set_index("model")

    for model_name in model_names:

        detected_count = int(
            event_comparison_df[model_name].sum()
        )

        missed_count = total_events - detected_count

        expected_detected = int(
            comparison_lookup.loc[
                model_name,
                "detected_handovers"
            ]
        )

        expected_missed = int(
            comparison_lookup.loc[
                model_name,
                "missed_handovers"
            ]
        )

        print(
            f"{model_name}: "
            f"{detected_count} detected, "
            f"{missed_count} missed"
        )

        assert detected_count == expected_detected, (
            f"Detected-event mismatch for {model_name}"
        )

        assert missed_count == expected_missed, (
            f"Missed-event mismatch for {model_name}"
        )

    # ========================================================
    # 3. MODEL AGREEMENT
    # ========================================================

    detections = event_comparison_df[model_names]

    detected_by_all = detections.all(axis=1)
    missed_by_all = ~detections.any(axis=1)

    disagreement_mask = ~(
        detected_by_all | missed_by_all
    )

    disagreements = event_comparison_df.loc[
        disagreement_mask
    ].copy()

    print("\n===== MODEL AGREEMENT =====")

    print(
        "Handovers detected by all models:",
        int(detected_by_all.sum())
    )

    print(
        "Handovers missed by all models:",
        int(missed_by_all.sum())
    )

    print(
        "Handovers with model disagreement:",
        len(disagreements)
    )

    assert (
        int(detected_by_all.sum())
        + int(missed_by_all.sum())
        + len(disagreements)
        == total_events
    ), "Model agreement categories do not sum to total events."

    assert int(detected_by_all.sum()) <= min(
        int(detections[name].sum())
        for name in model_names
    ), "All-model detections exceed an individual model."

    print("\n===== DIFFERENT DETECTION RESULTS =====")

    if disagreements.empty:

        print("All three models agree on every handover event.")

    else:

        print(disagreements.to_string(index=False))

    return event_comparison_df


# ============================================================
# 4. MAIN COMPARISON
# ============================================================

def main():

    # ========================================================
    # A. LOAD TRAIN AND VALIDATION DATA
    # ========================================================

    train_data, validation_data = load_train_validation_data()

    X_train, _ = prepare_features(train_data)
    X_validation, y_validation = prepare_features(validation_data)

    print("\n========= MODEL COMPARISON DATASET ==========")

    print("Training rows:", len(train_data))
    print("Validation rows:", len(validation_data))
    print("Training features:", X_train.shape[1])
    print("Validation features:", X_validation.shape[1])

    assert X_train.shape[1] == 30

    assert X_train.columns.equals(
        X_validation.columns
    )

    assert set(train_data["scenario_id"]).isdisjoint(
        set(validation_data["scenario_id"])
    )

    # ========================================================
    # B. LOAD SAVED MODELS
    # ========================================================

    logistic_model = joblib.load(
        MODEL_DIR / "logistic_tuned.joblib"
    )

    random_forest_model = joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )

    xgboost_model = XGBClassifier()

    xgboost_model.load_model(
        str(MODEL_DIR / "xgboost.json")
    )

    print("\nAll three tuned models loaded successfully!")

    # ========================================================
    # C. GENERATE VALIDATION PROBABILITIES
    # ========================================================

    # Logistic Regression includes its fitted scaler
    # inside the saved Pipeline.

    model_probabilities = {
        "Logistic Regression": (
            logistic_model.predict_proba(X_validation)[:, 1]
        ),

        "Random Forest": (
            random_forest_model.predict_proba(X_validation)[:, 1]
        ),

        "XGBoost": (
            xgboost_model.predict_proba(X_validation)[:, 1]
        ),
    }

    for model_name, probabilities in model_probabilities.items():

        assert len(probabilities) == len(validation_data), (
            f"Probability length mismatch for {model_name}"
        )

    print("Validation predictions generated successfully!")

    # ========================================================
    # D. UNIFIED METRIC COMPARISON
    # ========================================================

    comparison_results = []

    for model_name, probabilities in model_probabilities.items():

        threshold = OPERATING_THRESHOLDS[model_name]

        predictions = (
            np.asarray(probabilities) >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_validation,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_validation,
            predictions
        )

        ap = average_precision_score(
            y_validation,
            probabilities
        )

        event_result = evaluate_event_warnings(
            validation_data,
            probabilities,
            threshold
        )

        comparison_results.append({
            "model": model_name,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "average_precision": ap,
            **event_result
        })

    comparison_df = pd.DataFrame(comparison_results)

    comparison_df = comparison_df.sort_values(
        "false_alarm_episodes"
    ).reset_index(drop=True)

    print("\n========= UNIFIED MODEL COMPARISON =========")

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    # ========================================================
    # E. ACCURACY SUMMARY
    # ========================================================

    print("\n========= ACCURACY SUMMARY =========")

    accuracy_ranking = comparison_df.sort_values(
        "accuracy",
        ascending=False
    )

    for _, row in accuracy_ranking.iterrows():

        print(
            f"{row['model']}: "
            f"Accuracy={row['accuracy']:.2%}, "
            f"Balanced Accuracy={row['balanced_accuracy']:.2%}, "
            f"AP={row['average_precision']:.6f}"
        )

    # ========================================================
    # F. INDIVIDUAL HANDOVER COMPARISON
    # ========================================================

    compare_individual_handovers(
        validation_data,
        model_probabilities,
        comparison_df
    )


# ============================================================
# 5. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()