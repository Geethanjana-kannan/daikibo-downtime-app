import numpy as np
import pandas as pd


def build_tables(df: pd.DataFrame):
    """Turn raw telemetry (from pd.json_normalize) into three small summary tables."""
    df = df.rename(columns={
        "deviceID": "Device ID",
        "deviceType": "Device Type",
        "timestamp": "Timestamp",
        "location.factory": "Factory",
        "data.status": "Status",
        "data.temperature": "Temperature",
    })
    df["Is_Unhealthy"] = (df["Status"].str.lower() == "unhealthy").astype(int)
    df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
    df["Hour"] = pd.to_datetime(df["Timestamp"], unit="ms").dt.floor("h")
    df["Temp_Bucket"] = (df["Temperature"] // 5) * 5

    devices = df.groupby(["Device ID", "Factory", "Device Type"], as_index=False).agg(
        Messages=("Status", "size"),
        Unhealthy_Msgs=("Is_Unhealthy", "sum"),
        Avg_Temp=("Temperature", "mean"),
    )
    temps = (
        df.dropna(subset=["Temp_Bucket"])
        .groupby(["Device Type", "Temp_Bucket"], as_index=False)
        .agg(Messages=("Status", "size"), Unhealthy_Msgs=("Is_Unhealthy", "sum"))
    )
    trend = df.groupby(["Factory", "Hour"], as_index=False).agg(
        Messages=("Status", "size"), Unhealthy_Msgs=("Is_Unhealthy", "sum")
    )
    return devices, temps, trend


def train_model(temps: pd.DataFrame):
    """Train a small gradient-boosting model: P(unhealthy | device type, temperature)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    types = sorted(temps["Device Type"].unique())
    healthy = (temps["Messages"] - temps["Unhealthy_Msgs"]).clip(lower=0)

    def features(device_types, temp):
        X = pd.DataFrame({"Temp": np.asarray(temp, dtype=float)})
        for t in types:
            X[t] = (np.asarray(device_types) == t).astype(int)
        return X

    base = temps.assign(Temp=temps["Temp_Bucket"] + 2.5)
    bad = base.assign(y=1, w=temps["Unhealthy_Msgs"])
    good = base.assign(y=0, w=healthy)
    rows = pd.concat([bad, good])
    rows = rows[rows["w"] > 0].reset_index(drop=True)

    if rows["y"].nunique() < 2:
        return None

    X = features(rows["Device Type"], rows["Temp"])
    y, w = rows["y"], rows["w"]

    rng = np.random.RandomState(42)
    test = rng.rand(len(rows)) < 0.25
    model = HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=42)
    model.fit(X[~test], y[~test], sample_weight=w[~test])

    auc = None
    try:
        auc = roc_auc_score(y[test], model.predict_proba(X[test])[:, 1], sample_weight=w[test])
    except ValueError:
        pass

    def predict(device_type, temperature):
        temperature = np.atleast_1d(temperature).astype(float)
        Xp = features([device_type] * len(temperature), temperature)
        return model.predict_proba(Xp)[:, 1]

    return {"predict": predict, "auc": auc, "types": types}