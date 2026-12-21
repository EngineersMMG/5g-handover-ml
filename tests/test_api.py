import json
from pathlib import Path

import pandas as pd
import pytest

from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from api.main import app, MODEL_PATH


FIXTURE_DIR = Path(__file__).parent / "fixtures"

EXPECTED_THRESHOLD = 0.79400104

TEST_API_KEY = "local-pytest-only-key"

# Load sample inputs

def load_payload(filename):

    with open(FIXTURE_DIR / filename) as file:
        return json.load(file)


# Start the API for testing

@pytest.fixture(scope="module")
def client():

    with pytest.MonkeyPatch.context() as monkeypatch:

        monkeypatch.setenv(
            "HANDOVER_API_KEY",
            TEST_API_KEY
        )

        with TestClient(app) as test_client:

            test_client.headers.update({
                "X-API-Key": TEST_API_KEY
            })

            yield test_client


# Load a reference model

@pytest.fixture(scope="module")
def reference_model():

    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))

    return model


# Test 1: Health endpoint

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "ok"
    assert result["model_loaded"] is True
    assert result["number_of_features"] == 30
    assert result["threshold"] == EXPECTED_THRESHOLD


# Tests 2 and 3: Negative and positive predictions

@pytest.mark.parametrize(
    "filename, expected_warning",
    [
        ("negative.json", False),
        ("positive.json", True)
    ]
)
def test_prediction(
    client,
    reference_model,
    filename,
    expected_warning
):

    payload = load_payload(filename)

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    feature_names = (
        reference_model.get_booster().feature_names
    )

    X = pd.DataFrame(
        [payload["features"]],
        columns=feature_names
    )

    expected_probability = float(
        reference_model.predict_proba(X)[0, 1]
    )

    assert result["handover_probability"] == pytest.approx(
        expected_probability
    )

    assert result["handover_warning"] is expected_warning
    assert result["threshold"] == EXPECTED_THRESHOLD
    assert result["prediction_horizon_s"] == 1.0


# Test 4: Missing feature

def test_missing_feature(client):

    payload = load_payload("negative.json")

    removed_feature = next(iter(payload["features"]))

    del payload["features"][removed_feature]

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

    assert removed_feature in (
        response.json()["detail"]["missing_features"]
    )


# Test 5: Unexpected feature

def test_unexpected_feature(client):

    payload = load_payload("negative.json")

    payload["features"]["unexpected_feature"] = 123

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

    assert "unexpected_feature" in (
        response.json()["detail"]["unexpected_features"]
    )


# Test 6: Feature order consistency

def test_feature_order(client):

    payload = load_payload("positive.json")

    original_response = client.post(
        "/predict",
        json=payload
    )

    payload["features"] = dict(
        reversed(list(payload["features"].items()))
    )

    reordered_response = client.post(
        "/predict",
        json=payload
    )

    assert original_response.status_code == 200
    assert reordered_response.status_code == 200

    assert original_response.json() == (
        reordered_response.json()
    )


# Tests 7, 8 and 9: Invalid numerical values

@pytest.mark.parametrize(
    "invalid_value",
    ["not-a-number", "NaN", "Infinity"]
)
def test_invalid_value(client, invalid_value):

    payload = load_payload("negative.json")

    feature = next(iter(payload["features"]))

    payload["features"][feature] = invalid_value

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

def test_missing_api_key(client):

    payload = load_payload("positive.json")

    request = client.build_request(
        "POST",
        "/predict",
        json=payload
    )

    request.headers.pop("X-API-Key", None)

    response = client.send(request)

    assert response.status_code == 401


def test_invalid_api_key(client):

    payload = load_payload("positive.json")

    response = client.post(
        "/predict",
        json=payload,
        headers={
            "X-API-Key": "incorrect-key"
        }
    )

    assert response.status_code == 401