from data_utils import (load_train_validation_data, prepare_features)
import joblib

import pandas as pd

# Load our existing dataset splits
train_data, validation_data = load_train_validation_data()

# Select one simulation run 
run_id = 4141

# Select one actual handover
handover_time = 10.8

# Get the measurements before this handover
prior_window = validation_data[
    (validation_data["run_id"] == run_id)
    &
    (validation_data["time_s"] >= handover_time - 1.0)
    &
    (validation_data["time_s"] < handover_time)
]

print(prior_window[["time_s", "handover_event"]])

# Load the trained Logistic Regression pipeline
model = joblib.load("models/logistic_tuned.joblib")

# Extract the same 30 features used during training
X_window, _ = prepare_features(prior_window)

# Predict the probability of a handover 
probabilities = model.predict_proba(X_window)[:, 1]

# Add probabilities to our window
prior_window = prior_window.copy()
prior_window["probability"] = probabilities
print("\n========== HANDOVER PROBABILITY =========")
print(
    prior_window[
        ["time_s", "handover_event", "probability"]
    ].to_string(index=False)
)

# Convert probabilities into binary predictions
threshold = 0.3488768841102318
prior_window["prediction"] = (
    prior_window["probability"] >= threshold
).astype(int)
print("\n========== HANDOVER WARNING =========")
print(
    prior_window[
        ["time_s", "probability", "prediction"]
    ].to_string(index=False)
)

# Select rows where the model issued an alarm
warning_rows = prior_window[
    prior_window["prediction"] == 1
]

if warning_rows.empty: 
    print("No advance warning detected.")

else:
    first_warning_time = warning_rows["time_s"].min()
    last_warning_time = warning_rows["time_s"].max()

    first_lead_time = handover_time - first_warning_time
    last_lead_time = handover_time - last_warning_time

    print("\n========== WARNING LEAD TIME ==========")
    print(f"First warning: {first_warning_time:.1f} s")
    print(f"Last warning: {last_warning_time:.1f} s")
    print(f"First lead time: {first_lead_time:.2f} s")
    print(f"Last lead time: {last_lead_time:.2f} s")

# Find previous handovers in the same simulation run
previous_handovers = validation_data[
    (validation_data["run_id"] == run_id)
    &
    (validation_data["handover_event"] == 1)
    &
    (validation_data["time_s"] < handover_time)
]

print("\n===== PREVIOUS HANDOVERS =======")
print(
    previous_handovers[
        ["time_s", "handover_event"]
    ].to_string(index=False)
)

if previous_handovers.empty:
    previous_handover_time = None

else:
    previous_handover_time = previous_handovers["time_s"].max()

print("\nPrevious handover time:", previous_handover_time)

if previous_handover_time is not None:
    post_handover_window = prior_window[
        prior_window["time_s"] > previous_handover_time
    ].copy()

else:
    post_handover_window = prior_window.copy()

print("\n====== POST-HANDOVER WARNING WINDOW =========")
print(
    post_handover_window[
        ["time_s", "probability", "prediction"]
    ].to_string(index=False)
)

post_handover_window["previous_prediction"] = (
    post_handover_window["prediction"].shift(1)
)

print("\n========= CURRENT AND PREVIOUS PREDICTION ========")
print(
    post_handover_window[
        ["time_s", "prediction", "previous_prediction"]
    ].to_string(index=False)
)

post_handover_window["fresh_alarm"] = (
    (post_handover_window["prediction"] == 1)
    &
    (post_handover_window["previous_prediction"] == 0)
)

print("\n============ FRESH ALARM DETECTION ===============")
print(
    post_handover_window[
        [
            "time_s",
            "prediction",
            "previous_prediction",
            "fresh_alarm"
        ]
    ].to_string(index=False)
)

fresh_alarm_rows = post_handover_window[
    post_handover_window["fresh_alarm"]
]

if fresh_alarm_rows.empty:
    print("\nNo fresh alarm detection")

else:
    first_fresh_alarm_time = fresh_alarm_rows["time_s"].min()
    fresh_alarm_lead_time = (handover_time - first_fresh_alarm_time)
    print("\n============= FRESH ALARM LEAD TIME ==================")
    print(f"Fresh alarm at: {first_fresh_alarm_time:.1f} s")
    print(f"Lead time: {first_lead_time:.2f} s")

run_data = validation_data[
    validation_data["run_id"] == run_id
].sort_values("time_s").copy()

# Prepare the 30 input features
X_run, _ = prepare_features(run_data)

# Generate predictions for the complete run
run_data["probability"] = (
    model.predict_proba(X_run)[:, 1]
)

run_data["prediction"] = (
    run_data["probability"] >= threshold
).astype(int)

print("\n========== COMPLETE RUN INFORMATION ========")
print("Run ID:", run_id)
print("Number of measurements:", len(run_data))
print("Positive predictions:", run_data["prediction"].sum())

run_data["previous_prediction"] = (run_data["prediction"].shift(1))

run_data["fresh_alarm"] = (
    (run_data["prediction"] == 1)
    &
    (run_data["previous_prediction"] == 0)
)

inspect_window = run_data[
    (run_data["time_s"] >= 9.8)
    &
    (run_data["time_s"] <= 10.8)
]

print("\n======= FULL-RUN FRESH ALARM CHECK =====")
print(
    inspect_window[
        [
            "time_s",
            "prediction",
            "previous_prediction",
            "fresh_alarm"
        ]
    ].to_string(index=False)
)

handover_times = run_data.loc[
    run_data["handover_event"] == 1,
    "time_s"
].to_numpy()

print("\n======= HANDOVER IN RUN ========")
print(handover_times)

print("\n======= LEAD TIME FOR EACH HANDOVER =======")

lead_time_results = []

for index, ho_time in enumerate(handover_times):

    # Select measurements in the preceding 1 second
    window = run_data[
        (run_data["time_s"] >= ho_time - 1.0)
        &
        (run_data["time_s"] < ho_time)
    ]

    # Exclude measurements before or at the previous HO
    if index > 0:
        previous_ho_time = handover_times[index - 1]

        window = window[
            window["time_s"] > previous_ho_time
        ]

    # Find positive warnings
    warning_rows = window[window["prediction"] == 1]

    # Find newly triggered alarms
    fresh_rows = window[window["fresh_alarm"]]

    if warning_rows.empty:
        first_lead = None
    else:
        first_lead = round(
            ho_time - warning_rows["time_s"].min(), 2
        )
    if fresh_rows.empty:
        fresh_lead = None
    else:
        fresh_lead = round(
            ho_time - fresh_rows["time_s"].min(), 2
        )

    lead_time_results.append({
        "run_id": run_id,
        "handover_time": ho_time,
        "first_lead_time": first_lead,
        "fresh_lead_time": fresh_lead
    })

# Convert collected results into a DataFrame
lead_time_df = pd.DataFrame(lead_time_results)

print("\n========= HANDOVER LEAD TIME DATAFRAME ======")
print(lead_time_df.to_string(index=False))

mean_first_lead = lead_time_df["first_lead_time"].mean()
mean_fresh_lead = lead_time_df["fresh_lead_time"].mean()

print("\n======= MEAN WARNING LEAD TIME =======")
print(f"Mean first lead: {mean_first_lead:.3f} s")
print(f"Mean fresh lead: {mean_fresh_lead:.3f} s")

median_first_lead = lead_time_df["first_lead_time"].median()
median_fresh_lead = lead_time_df["fresh_lead_time"].median()

print("\n======= MEDIAN WARNING LEAD TIME =======")
print(f"Median first lead: {median_first_lead:.3f} s")
print(f"Median fresh lead: {median_fresh_lead:.3f} s")

total_handovers = len(lead_time_df)

first_warning_count = (
    lead_time_df["first_lead_time"].notna().sum()
)

fresh_warning_count = (
    lead_time_df["fresh_lead_time"].notna().sum()
)

first_warning_coverage = (first_warning_count / total_handovers)

fresh_warning_coverage = (fresh_warning_count / total_handovers)

print("\n====== WARNING COVERAGE ========")
print(f"Total handovers: {total_handovers}")
print(f"First warnings: {first_warning_count}")
print(f"Fresh warnings: {fresh_warning_count}")

print(f"First-warning coverage: {first_warning_coverage:.2%}")
print(f"Fresh-warning coverage: {fresh_warning_coverage:.2%}")

# Minimum advance warning requirement
minimum_lead_time = 0.4

# Count handovers with sufficiently early warning
early_warning_count = (
    lead_time_df["first_lead_time"] >= minimum_lead_time
).sum()

# Calculate coverage across all handovers
early_warning_coverage = (early_warning_count / total_handovers)

print("\n====== EARLY WARNING COVERAGE ======")
print("Minimum lead time:", minimum_lead_time, "s")
print("Early warnings:", early_warning_count)
print(
    f"Early-warning coverage: "
    f"{early_warning_coverage:.2%}"
    )

fresh_early_count = (
    lead_time_df["fresh_lead_time"] >= minimum_lead_time
).sum()

fresh_early_coverage = (fresh_early_count / total_handovers)

print("\n====== FRESH EARLY WARNING COVERAGE ======")
print("Early warnings:", early_warning_count)
print(
    f"Fresh early-warning coverage: "
    f"{fresh_early_coverage:.2%}"
    )

#======================================================
# ANALYZE ALL VALIDATION RUNS
#======================================================

all_runs = validation_data.sort_values(
    ["run_id", "time_s"]
).copy()

print("\n========= FULL VALIDATION DATASET ==============")
print("Total rows", len(all_runs))
print("Total runs", all_runs["run_id"].nunique())
print(
    "Total handovers:",
    int(all_runs["handover_event"].sum())
)

# Prepare all validation features
X_all, _ = prepare_features(all_runs)

# Predict handover probabilities
all_runs["probability"] = (
    model.predict_proba(X_all)[:, 1]
)

# Convert probabilities to warnings
all_runs["prediction"] = (
    all_runs["probability"] >= threshold
).astype(int)

print("\n========= FULL VALIDATION PREDICTIONS ======")
print("Predicted rows:", len(all_runs))
print(
    "Positive predictions:",
    int(all_runs["prediction"].sum())
)

# Find the previous prediction within each run
all_runs["previous_prediction"] = (
    all_runs.groupby("run_id")["prediction"].shift(1)
)

# Detect 0-to-1 alarm transactions
all_runs["fresh_alarm"] = (
    (all_runs["prediction"] == 1)
    &
    (all_runs["previous_prediction"] == 0)
)

print("\n======== FRESH ALARM ACROSS ALL RUNS ========")
print(
    "Total fresh alarms:",
    int(all_runs["fresh_alarm"].sum())
)

all_handover_results = []

for current_run_id, current_run in all_runs.groupby("run_id"):

    current_run = current_run.sort_values("time_s")
    handover_times = current_run.loc[
        current_run["handover_event"] == 1,
        "time_s"
    ].to_numpy()

    for index, ho_time in enumerate(handover_times):
        if index == 0:
            previous_ho_time = None
        else:
            previous_ho_time = handover_times[index - 1]
        
        # Select prediction before the current behavior
        warning_window = current_run[
            (current_run["time_s"] >= ho_time - 1.0)
            &
            (current_run["time_s"] < ho_time)
        ]

        # Exclude warnings from before the previous handover
        if previous_ho_time is not None:
            warning_window = warning_window[
                warning_window["time_s"] > previous_ho_time
            ]

        # All positive warnings in the window
        warning_rows = warning_window[
            warning_window["prediction"] == 1
        ]

        # Newly triggered alarms in the window
        fresh_rows = warning_window[warning_window["fresh_alarm"]]

        # First positive warning lead time
        if warning_rows.empty:
            first_lead = None
        else:
            first_lead = round(
                ho_time - warning_rows["time_s"].min(), 2
            )
        
        # First fresh alarm lead time
        if fresh_rows.empty:
            fresh_lead = None
        else:
            fresh_lead = round(
                ho_time - fresh_rows["time_s"].min(), 2
            )

        all_handover_results.append({
            "run_id": current_run_id,
            "handover_time": ho_time,
            "previous_handover_time": previous_ho_time,
            "first_lead_time": first_lead,
            "fresh_lead_time": fresh_lead
        })

all_handover_df = pd.DataFrame(all_handover_results)
print("\n======== RUN 4141 VERIFICATION ==========")
print(all_handover_df[all_handover_df["run_id"] == 4141].to_string(index=False))
print("\n======== FULL VALIDATION COUNT =======")
print("Total handovers", len(all_handover_df))
print(
    "Handovers with first warnings:",
    all_handover_df["first_lead_time"].notna().sum()
)
print(
    "Handovers with fresh alarms:",
    all_handover_df["fresh_lead_time"].notna().sum()
)

#===================================================
# FULL VALIDATION LEAD-TIME STATISTICS
#===================================================
mean_first = all_handover_df["first_lead_time"].mean()
mean_fresh = all_handover_df["fresh_lead_time"].mean()
median_first = all_handover_df["first_lead_time"].median()
median_fresh = all_handover_df["fresh_lead_time"].median()

print("\n=========  FULL VALIDATION LEAD TIME ==================")
print(f"Mean first lead: {mean_first:.3f} s")
print(f"Mean fresh lead: {mean_fresh:.3f} s")
print(f"Median first lead: {median_first:.3f} s")
print(f"Median fresh lead: {median_fresh:.3f} s")

# Total actual handovers
total_events = len(all_handover_df)

# Count available warnings 
first_count = (
    all_handover_df["first_lead_time"].notna().sum()
)

fresh_count = (
    all_handover_df["fresh_lead_time"].notna().sum()
)

# Calculate coverage
first_coverage = first_count / total_events
fresh_coverage = fresh_count / total_events

print("\n======== FULL VALIDATION WARNING COVERAGE =======")
print(f"First-warning coverage: {first_coverage:.2%}")
print(f"Fresh-warning coverage: {fresh_coverage:.2%}")

# Minimum lead time
minimum_lead = 0.4

# Count sufficiently early warnings
early_first_count = (
    all_handover_df["first_lead_time"] >= minimum_lead
).sum()

early_fresh_count = (
    all_handover_df["fresh_lead_time"] >= minimum_lead
).sum()

# Coverage across ALL handovers
early_first_coverage = early_first_count / total_events
early_fresh_coverage = early_fresh_count / total_events

print("\n======== FULL VALIDATION EARLY WARNING COVERAGE =======")
print("Minimum lead time:", minimum_lead, "s")
print("Early first warnings:", early_first_count)
print("Early fresh-warnings:", fresh_early_count)

print(
    f"Early first-warning coverage: "
    f"{early_first_coverage:.2%}"
)

print(
    f"Early fresh-warning coverage: "
    f"{early_fresh_coverage:.2%}"
)