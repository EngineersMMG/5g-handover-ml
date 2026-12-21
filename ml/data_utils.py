import pandas as pd

TARGET = "handover_next_1s"

METADATA_COLUMNS = ["scenario_id", "run_id", "repeat_id", "time_s", "handover_event", TARGET]

def load_train_validation_data():

    data = pd.read_csv("data/processed/feature-dataset.csv")
    train_scenarios = pd.read_csv("data/splits/train_scenarios.csv")["scenario_id"]
    validation_scenarios = pd.read_csv("data/splits/validation_scenarios.csv")["scenario_id"]

    # Verify that scenarios do not overlap
    assert set(train_scenarios).isdisjoint(set(validation_scenarios))

    train_data = data[data["scenario_id"].isin(train_scenarios)].copy()
    validation_data = data[data["scenario_id"].isin(validation_scenarios)].copy() 

    return train_data, validation_data

def prepare_features(data):

    X = data.drop(columns=METADATA_COLUMNS)
    y = data[TARGET]

    assert X.shape[1] == 30, (
        f"Expected 30 features, got {X.shape[1]}"
    )

    return X, y

def load_training_data():

    data = pd.read_csv("data/processed/feature-dataset.csv")
    train_scenarios = pd.read_csv("data/splits/train_scenarios.csv")["scenario_id"]

    train_data = data[data["scenario_id"].isin(train_scenarios)].copy()

    return train_data


def load_test_data():

    data = pd.read_csv("data/processed/feature-dataset.csv")

    train_scenarios = pd.read_csv(
        "data/splits/train_scenarios.csv"
    )["scenario_id"]

    validation_scenarios = pd.read_csv(
        "data/splits/validation_scenarios.csv"
    )["scenario_id"]

    test_scenarios = pd.read_csv(
        "data/splits/test_scenarios.csv"
    )["scenario_id"]

    assert set(test_scenarios).isdisjoint(set(train_scenarios))

    assert set(test_scenarios).isdisjoint(set(validation_scenarios))

    test_data = data[
        data["scenario_id"].isin(test_scenarios)
    ].copy()

    return test_data