import pandas as pd 

# Load the saved event-level results
df = pd.read_csv(
    "reports/validation_warning_lead_time_events.csv"
)

# Sort events within each model and simulation run
df = df.sort_values(
    ["model", "run_id", "handover_time_s"]
).copy()

# Find the previous handover 
df["previous_ho_time"] = (
    df.groupby(["model", "run_id"])["handover_time_s"]
    .shift(1)
)

# Reconstruct the timestamp of the first positive warning
df["first_warning_time"] = (
    df["handover_time_s"]
    - df["first_warning_lead_s"]
)

# Did the warning occur before or at the previous handover?
df["overlapping_warning"] = (
    df["previous_ho_time"].notna()
    &
    (
        df["first_warning_time"]
        <= df["previous_ho_time"]
    )
)

print("\n======== OVERLAPPING WARNING COUNTS ===========")

print(
    df.groupby("model")["overlapping_warning"]
    .sum()
    .to_string()
)
