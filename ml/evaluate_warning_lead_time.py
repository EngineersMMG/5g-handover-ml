"""Evaluate handover warning lead times using two definitions.

Run from the project repository root:
    python3 ml/evaluate_warning_lead_time.py

Uses saved models, fixed thresholds and validation data only.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from data_utils import (
    load_train_validation_data,
    prepare_features
)

from evaluation_utils import evaluate_event_warnings


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("reports")

PREDICTION_WINDOW_S = 1.0

MINIMUM_LEAD_TIMES_S = (0.2, 0.4, 0.6, 0.8)

OPERATING_THRESHOLDS = {
    "Logistic Regression": 0.3488768841102318,
    "Random Forest": 0.684,
    "XGBoost": 0.79400104,
}


# ============================================================
# 2. EVALUATE A PREDICTION WINDOW
# ============================================================

def evaluate_window(
    times,
    predictions,
    fresh,
    start_index,
    end_index,
    handover_time
):

    prior_times = times[start_index:end_index]

    prior_predictions = predictions[start_index:end_index]

    positive_times = prior_times[prior_predictions == 1]

    fresh_times = prior_times[fresh[start_index:end_index]]

    has_history = len(prior_times) > 0

    detected = len(positive_times) > 0

    has_fresh_warning = len(fresh_times) > 0

    return {
        "prior_samples": len(prior_times),

        "has_prior_samples": has_history,

        "detected": detected,

        "first_warning_lead_s": (
            handover_time - float(positive_times[0])
            if detected else np.nan
        ),

        "last_warning_lead_s": (
            handover_time - float(positive_times[-1])
            if detected else np.nan
        ),

        "fresh_warning": has_fresh_warning,

        "first_fresh_warning_lead_s": (
            handover_time - float(fresh_times[0])
            if has_fresh_warning else np.nan
        ),
    }


# ============================================================
# 3. ANALYZE INDIVIDUAL HANDOVER EVENTS
# ============================================================

def analyze_events(
    validation_data,
    probabilities,
    threshold,
    model_name
):

    probabilities = np.asarray(probabilities)

    if len(probabilities) != len(validation_data):
        raise ValueError(
            f"Prediction count mismatch: {model_name}"
        )

    evaluation_data = validation_data[
        ["run_id", "time_s", "handover_event"]
    ].copy()

    evaluation_data["prediction"] = (
        probabilities >= threshold
    ).astype(np.int8)

    results = []

    for run_id, run_data in evaluation_data.groupby(
        "run_id",
        sort=False
    ):

        run_data = run_data.sort_values(
            "time_s",
            kind="stable"
        )

        times = run_data["time_s"].to_numpy(dtype=float)

        predictions = run_data["prediction"].to_numpy(
            dtype=np.int8
        )

        events = run_data["handover_event"].to_numpy()

        # Identify fresh 0-to-1 alarm transitions across
        # the entire simulation run.

        fresh = np.zeros(len(predictions), dtype=bool)

        fresh[1:] = (
            (predictions[1:] == 1)
            &
            (predictions[:-1] == 0)
        )

        previous_handover_time = None

        for event_index in np.flatnonzero(events == 1):

            handover_time = float(times[event_index])

            # --------------------------------------------
            # Original one-second prediction window
            # --------------------------------------------

            start_index = int(
                np.searchsorted(
                    times,
                    handover_time - PREDICTION_WINDOW_S,
                    side="left"
                )
            )

            end_index = int(
                np.searchsorted(
                    times,
                    handover_time,
                    side="left"
                )
            )

            original_result = evaluate_window(
                times,
                predictions,
                fresh,
                start_index,
                end_index,
                handover_time
            )

            # --------------------------------------------
            # Independent prediction window
            # --------------------------------------------

            strict_start_index = start_index

            if previous_handover_time is not None:

                strict_start_index = max(
                    start_index,
                    int(
                        np.searchsorted(
                            times,
                            previous_handover_time,
                            side="right"
                        )
                    )
                )

            strict_result = evaluate_window(
                times,
                predictions,
                fresh,
                strict_start_index,
                end_index,
                handover_time
            )

            # --------------------------------------------
            # Identify overlapping first warnings
            # --------------------------------------------

            overlapping_warning = False

            if (
                previous_handover_time is not None
                and original_result["detected"]
            ):

                prior_positive_times = times[
                    start_index:end_index
                ][
                    predictions[start_index:end_index] == 1
                ]

                first_warning_time = prior_positive_times[0]

                overlapping_warning = (
                    first_warning_time <= previous_handover_time
                )

            # --------------------------------------------
            # Save both evaluation definitions
            # --------------------------------------------

            results.append({
                "model": model_name,

                "run_id": run_id,

                "handover_time_s": handover_time,

                "previous_handover_time_s": (
                    previous_handover_time
                ),

                "overlapping_warning": overlapping_warning,

                **original_result,

                **{
                    f"strict_{key}": value
                    for key, value in strict_result.items()
                }
            })

            previous_handover_time = handover_time

    return pd.DataFrame(results)


# ============================================================
# 4. SUMMARIZE MODEL PERFORMANCE
# ============================================================

def summarize_model(events, threshold):

    total = len(events)

    summary = {
        "model": events["model"].iloc[0],

        "threshold": threshold,

        "total_handovers": total,

        "overlapping_warnings": int(
            events["overlapping_warning"].sum()
        ),
    }

    # Calculate the same metrics for both window definitions.
    # Empty prefix = original window.
    # strict_ prefix = independent window.

    for prefix in ("", "strict_"):

        detected = int(
            events[f"{prefix}detected"].sum()
        )

        with_history = int(
            events[f"{prefix}has_prior_samples"].sum()
        )

        fresh = int(
            events[f"{prefix}fresh_warning"].sum()
        )

        summary.update({
            f"{prefix}handovers_with_prior_samples": (
                with_history
            ),

            f"{prefix}no_prior_samples": (
                total - with_history
            ),

            f"{prefix}detected": detected,

            f"{prefix}missed": total - detected,

            f"{prefix}event_recall": (
                detected / total
                if total else np.nan
            ),

            f"{prefix}fresh_warning_events": fresh,

            f"{prefix}fresh_warning_rate": (
                fresh / total
                if total else np.nan
            ),

            f"{prefix}median_first_lead_s": (
                events[f"{prefix}first_warning_lead_s"].median()
            ),

            f"{prefix}mean_first_lead_s": (
                events[f"{prefix}first_warning_lead_s"].mean()
            ),

            f"{prefix}median_last_lead_s": (
                events[f"{prefix}last_warning_lead_s"].median()
            ),

            f"{prefix}median_fresh_lead_s": (
                events[
                    f"{prefix}first_fresh_warning_lead_s"
                ].median()
            ),
        })

        # Coverage at different minimum warning lead times.

        for minimum in MINIMUM_LEAD_TIMES_S:

            suffix = str(minimum).replace(".", "_")

            count = int(
                (
                    events[f"{prefix}first_warning_lead_s"]
                    >= minimum - 1e-9
                ).sum()
            )

            fresh_count = int(
                (
                    events[
                        f"{prefix}first_fresh_warning_lead_s"
                    ]
                    >= minimum - 1e-9
                ).sum()
            )

            summary[
                f"{prefix}warn_at_least_{suffix}s"
            ] = count

            summary[
                f"{prefix}coverage_at_least_{suffix}s"
            ] = (
                count / total
                if total else np.nan
            )

            summary[
                f"{prefix}fresh_warn_at_least_{suffix}s"
            ] = fresh_count

            summary[
                f"{prefix}fresh_coverage_at_least_{suffix}s"
            ] = (
                fresh_count / total
                if total else np.nan
            )

    summary["lost_independent_detections"] = (
        summary["detected"] - summary["strict_detected"]
    )

    return summary


# ============================================================
# 5. MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Load validation data
    # --------------------------------------------------------

    train_data, validation_data = (
        load_train_validation_data()
    )

    X_train, _ = prepare_features(train_data)

    X_validation, _ = prepare_features(validation_data)

    assert X_train.columns.equals(X_validation.columns)

    assert X_validation.shape[1] == 30

    assert set(train_data["scenario_id"]).isdisjoint(
        set(validation_data["scenario_id"])
    )

    print("\n===== WARNING LEAD-TIME DATASET =====")

    print("Validation rows:", len(validation_data))

    print(
        "Validation runs:",
        validation_data["run_id"].nunique()
    )

    print(
        "Validation handovers:",
        int(validation_data["handover_event"].sum())
    )

    # --------------------------------------------------------
    # Load saved models
    # --------------------------------------------------------

    logistic_model = joblib.load(
        MODEL_DIR / "logistic_tuned.joblib"
    )

    forest_model = joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )

    xgboost_model = XGBClassifier()

    xgboost_model.load_model(
        str(MODEL_DIR / "xgboost.json")
    )

    print("\nAll models loaded successfully!")

    # --------------------------------------------------------
    # Generate probabilities
    # --------------------------------------------------------

    model_probabilities = {
        "Logistic Regression":
            logistic_model.predict_proba(X_validation)[:, 1],

        "Random Forest":
            forest_model.predict_proba(X_validation)[:, 1],

        "XGBoost":
            xgboost_model.predict_proba(X_validation)[:, 1],
    }

    all_events = []

    summaries = []

    # --------------------------------------------------------
    # Evaluate each model
    # --------------------------------------------------------

    for model_name, probabilities in model_probabilities.items():

        threshold = OPERATING_THRESHOLDS[model_name]

        print(f"\nEvaluating {model_name}...")

        events = analyze_events(
            validation_data,
            probabilities,
            threshold,
            model_name
        )

        summary = summarize_model(
            events,
            threshold
        )

        # Verify original event counts against the shared
        # evaluation function.

        reference = evaluate_event_warnings(
            validation_data,
            probabilities,
            threshold
        )

        assert (
            summary["detected"]
            == reference["detected_handovers"]
        )

        assert (
            summary["missed"]
            == reference["missed_handovers"]
        )

        # The independent window is a subset of
        # the original prediction window.

        assert (
            events["strict_prior_samples"]
            <= events["prior_samples"]
        ).all()

        assert (
            ~events["strict_detected"]
            | events["detected"]
        ).all()

        assert (
            ~events["strict_fresh_warning"]
            | events["fresh_warning"]
        ).all()

        assert (
            summary["strict_detected"]
            <= summary["detected"]
        )

        assert (
            summary["strict_fresh_warning_events"]
            <= summary["fresh_warning_events"]
        )

        assert (
            len(events)
            == int(validation_data["handover_event"].sum())
        )

        all_events.append(events)

        summaries.append(summary)

    events_df = pd.concat(
        all_events,
        ignore_index=True
    )

    summary_df = pd.DataFrame(summaries)

    # ========================================================
    # 6. ORIGINAL WARNING EVALUATION
    # ========================================================

    print("\n===== ORIGINAL WARNING EVALUATION =====")

    original_columns = [
        "model",
        "detected",
        "missed",
        "no_prior_samples",
        "event_recall",
        "median_first_lead_s",
        "mean_first_lead_s",
        "fresh_warning_events",
        "fresh_warning_rate",
    ]

    print(
        summary_df[original_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # ========================================================
    # 7. INDEPENDENT WARNING EVALUATION
    # ========================================================

    print("\n===== INDEPENDENT WARNING EVALUATION =====")

    strict_columns = [
        "model",
        "strict_detected",
        "strict_missed",
        "strict_no_prior_samples",
        "strict_event_recall",
        "strict_median_first_lead_s",
        "strict_mean_first_lead_s",
        "strict_fresh_warning_events",
        "strict_fresh_warning_rate",
    ]

    print(
        summary_df[strict_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # ========================================================
    # 8. OVERLAPPING WARNING ANALYSIS
    # ========================================================

    print("\n===== OVERLAPPING WARNING ANALYSIS =====")

    overlap_columns = [
        "model",
        "overlapping_warnings",
        "detected",
        "strict_detected",
        "lost_independent_detections",
    ]

    print(
        summary_df[overlap_columns].to_string(index=False)
    )

    # ========================================================
    # 9. ADVANCE WARNING COVERAGE
    # ========================================================

    print("\n===== ADVANCE WARNING COVERAGE =====")

    for _, row in summary_df.iterrows():

        print(f"\n{row['model']}")

        for minimum in MINIMUM_LEAD_TIMES_S:

            suffix = str(minimum).replace(".", "_")

            original_coverage = row[
                f"coverage_at_least_{suffix}s"
            ]

            strict_coverage = row[
                f"strict_coverage_at_least_{suffix}s"
            ]

            strict_fresh_coverage = row[
                f"strict_fresh_coverage_at_least_{suffix}s"
            ]

            print(
                f">= {minimum:.1f} s | "
                f"Original: {original_coverage:.2%} | "
                f"Independent: {strict_coverage:.2%} | "
                f"Independent fresh: {strict_fresh_coverage:.2%}"
            )

    # ========================================================
    # 10. SAVE REPORTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        OUTPUT_DIR
        / "validation_warning_lead_time_summary.csv"
    )

    events_path = (
        OUTPUT_DIR
        / "validation_warning_lead_time_events.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    events_df.to_csv(
        events_path,
        index=False
    )

    print("\n===== SAVED REPORTS =====")

    print("Summary:", summary_path)

    print("Event details:", events_path)

    print(
        "\nNote: These results represent retrospective "
        "A3 handover warning performance."
    )

    print(
        "They do not demonstrate actual handover reduction "
        "or real-time controller performance."
    )


if __name__ == "__main__":
    main()