import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def build_tables(df: pd.DataFrame):

    df = df.rename(columns={
        "deviceID": "Device ID",
        "deviceType": "Device Type",
        "timestamp": "Timestamp",
        "location.factory": "Factory",
        "data.status": "Status",
        "data.temperature": "Temperature",
    })

    df["Status"] = df["Status"].fillna("").astype(str)

    df["Is_Unhealthy"] = (
        df["Status"].str.lower() == "unhealthy"
    ).astype(int)

    df["Temperature"] = pd.to_numeric(
        df["Temperature"],
        errors="coerce"
    )

    df["Timestamp"] = pd.to_numeric(
        df["Timestamp"],
        errors="coerce"
    )

    df["Hour"] = pd.to_datetime(
        df["Timestamp"],
        unit="ms",
        errors="coerce"
    ).dt.floor("h")

    df["Temp_Bucket"] = (
        np.floor(df["Temperature"] / 5) * 5
    )

    devices = (
        df.groupby(
            ["Device ID", "Factory", "Device Type"],
            as_index=False
        )
        .agg(
            Messages=("Status", "size"),
            Unhealthy_Msgs=("Is_Unhealthy", "sum"),
            Avg_Temp=("Temperature", "mean")
        )
    )

    temps = (
        df.dropna(subset=["Temp_Bucket", "Device Type"])
        .groupby(
            ["Device Type", "Temp_Bucket"],
            as_index=False
        )
        .agg(
            Messages=("Status", "size"),
            Unhealthy_Msgs=("Is_Unhealthy", "sum")
        )
    )

    trend = (
        df.dropna(subset=["Hour"])
        .groupby(
            ["Factory", "Hour"],
            as_index=False
        )
        .agg(
            Messages=("Status", "size"),
            Unhealthy_Msgs=("Is_Unhealthy", "sum")
        )
    )

    return devices, temps, trend


def train_model(temps: pd.DataFrame):
    """
    Train a regularized logistic regression model
    using weighted healthy and unhealthy observations.

    The model estimates:
    P(unhealthy | device type, temperature)
    """

    required = {
        "Device Type",
        "Temp_Bucket",
        "Messages",
        "Unhealthy_Msgs"
    }

    if not required.issubset(temps.columns):
        return None

    data = temps.copy()

    data["Messages"] = pd.to_numeric(
        data["Messages"], errors="coerce"
    )

    data["Unhealthy_Msgs"] = pd.to_numeric(
        data["Unhealthy_Msgs"], errors="coerce"
    )

    data["Temp_Bucket"] = pd.to_numeric(
        data["Temp_Bucket"], errors="coerce"
    )

    data = data.dropna(
        subset=[
            "Device Type",
            "Temp_Bucket",
            "Messages",
            "Unhealthy_Msgs"
        ]
    )

    data = data[
        (data["Messages"] > 0) &
        (data["Unhealthy_Msgs"] >= 0)
    ]

    data["Unhealthy_Msgs"] = data[
        "Unhealthy_Msgs"
    ].clip(upper=data["Messages"])

    if data.empty:
        return None

    types = sorted(
        data["Device Type"].astype(str).unique()
    )

    # Convert aggregated counts into weighted observations.

    healthy = (
        data["Messages"] - data["Unhealthy_Msgs"]
    ).clip(lower=0)

    base = data.assign(
        Temp=data["Temp_Bucket"] + 2.5,
        Device_Type=data["Device Type"].astype(str)
    )

    bad = base.assign(
        y=1,
        weight=data["Unhealthy_Msgs"]
    )

    good = base.assign(
        y=0,
        weight=healthy
    )

    rows = pd.concat(
        [bad, good],
        ignore_index=True
    )

    rows = rows[rows["weight"] > 0].copy()

    if rows["y"].nunique() < 2:
        return None

    # Create numerical features.

    def features(device_types, temperatures):

        device_types = np.asarray(
            device_types, dtype=str
        )

        temperatures = np.asarray(
            temperatures, dtype=float
        )

        X = pd.DataFrame({
            "Temperature": temperatures
        })

        for device in types:
            X["Device_" + device] = (
                device_types == device
            ).astype(int)

        return X

    X = features(
        rows["Device_Type"],
        rows["Temp"]
    )

    y = rows["y"].astype(int)
    weights = rows["weight"].astype(float)

    # Train regularized logistic regression.
    # Do not artificially balance classes because
    # we want probabilities reflecting real failure rates.

    model = LogisticRegression(
        C=0.1,
        max_iter=2000,
        random_state=42
    )

    try:

        model.fit(
            X,
            y,
            sample_weight=weights
        )

    except (ValueError, FloatingPointError):
        return None

    # Prediction function.

    def predict(device_type, temperature):

        temperature = np.atleast_1d(
            temperature
        ).astype(float)

        device_type = str(device_type)

        if device_type not in types:
            raise ValueError(
                "Unknown device type: " + device_type
            )

        Xp = features(
            [device_type] * len(temperature),
            temperature
        )

        return model.predict_proba(Xp)[:, 1]

    # No hold-out score is reported here.
    # A trustworthy independent validation score
    # requires a suitable split of the raw telemetry.

    return {
        "predict": predict,
        "auc": None,
        "types": types,
        "model_name": "Regularized Logistic Regression",
        "training_messages": int(weights.sum()),
        "unhealthy_messages": int(
            rows.loc[rows["y"] == 1, "weight"].sum()
        )
    }