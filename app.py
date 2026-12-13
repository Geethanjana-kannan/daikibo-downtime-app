import json
import pandas as pd
import plotly.express as px
import streamlit as st

from analysis import build_tables, train_model

st.set_page_config(
    page_title="Daikibo Downtime Analysis",
    layout="wide"
)

st.title("Daikibo Downtime Analysis")
st.caption("Each unhealthy message counts as 10 minutes of potential downtime.")


# ---------- DATA LOADING ----------

@st.cache_data
def tables_from_json(raw):
    return build_tables(pd.json_normalize(json.loads(raw)))


@st.cache_data
def tables_from_csv():
    return (
        pd.read_csv("device_summary.csv"),
        pd.read_csv("temp_summary.csv"),
        pd.read_csv("trend_summary.csv", parse_dates=["Hour"]),
    )


@st.cache_resource
def get_model(temps):
    return train_model(temps)


uploaded = st.file_uploader(
    "Upload your own telemetry JSON (optional)",
    type="json"
)

if uploaded is not None:
    devices, temps, trend = tables_from_json(uploaded.read())
    st.success("Showing your uploaded file.")

else:
    try:
        devices, temps, trend = tables_from_csv()
        st.info(
            "Showing the Daikibo demo data. "
            "Upload your own telemetry JSON above to analyse it."
        )

    except FileNotFoundError:
        st.warning("Upload a telemetry JSON file to begin.")
        st.stop()


# ---------- DOWNTIME CALCULATION ----------

devices["Downtime_Min"] = devices["Unhealthy_Msgs"] * 10

by_factory = (
    devices.groupby("Factory", as_index=False)["Downtime_Min"]
    .sum()
    .sort_values("Downtime_Min", ascending=False)
)

if by_factory.empty:
    st.warning("No factory data available.")
    st.stop()

worst = by_factory.iloc[0]


# ---------- DASHBOARD METRICS ----------

c1, c2, c3 = st.columns(3)

c1.metric(
    "Total messages",
    f"{int(devices['Messages'].sum()):,}"
)

c2.metric(
    "Total downtime (min)",
    f"{int(devices['Downtime_Min'].sum()):,}"
)

c3.metric(
    "Worst factory",
    worst["Factory"],
    f"{int(worst['Downtime_Min']):,} min"
)


# ---------- TABS ----------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Overview",
        "Trends and temperature",
        "Risk and prediction",
        "Cost"
    ]
)


# ==========================================
# TAB 1: OVERVIEW
# ==========================================

with tab1:

    left, right = st.columns(2)

    with left:

        st.subheader("Downtime per Factory")

        st.plotly_chart(
            px.bar(
                by_factory,
                x="Factory",
                y="Downtime_Min"
            ),
            use_container_width=True
        )

    with right:

        choice = st.selectbox(
            "Filter by factory",
            ["All factories"] + by_factory["Factory"].tolist()
        )

        sub = (
            devices if choice == "All factories"
            else devices[devices["Factory"] == choice]
        )

        by_device = (
            sub.groupby("Device Type", as_index=False)["Downtime_Min"]
            .sum()
            .sort_values("Downtime_Min", ascending=False)
        )

        st.subheader(f"Downtime per Device Type ({choice})")

        st.plotly_chart(
            px.bar(
                by_device,
                x="Device Type",
                y="Downtime_Min"
            ),
            use_container_width=True
        )


# ==========================================
# TAB 2: TRENDS AND TEMPERATURE
# ==========================================

with tab2:

    st.subheader("Downtime over time")

    step = st.radio(
        "View by",
        ["Daily", "Hourly"],
        horizontal=True
    )

    t = trend.copy()

    if step == "Daily":

        t = (
            t.groupby(
                ["Factory", pd.Grouper(key="Hour", freq="D")]
            )[["Unhealthy_Msgs"]]
            .sum()
            .reset_index()
        )

    t["Downtime_Min"] = t["Unhealthy_Msgs"] * 10

    st.plotly_chart(
        px.line(
            t,
            x="Hour",
            y="Downtime_Min",
            color="Factory",
            labels={"Hour": "Time"}
        ),
        use_container_width=True
    )

    st.subheader("At what temperature do machines fail?")

    kind = st.selectbox(
        "Device type",
        ["All"] + sorted(temps["Device Type"].unique().tolist())
    )

    tt = (
        temps if kind == "All"
        else temps[temps["Device Type"] == kind]
    )

    tt = (
        tt.groupby("Temp_Bucket", as_index=False)[
            ["Messages", "Unhealthy_Msgs"]
        ]
        .sum()
    )

    tt["Unhealthy_Rate_%"] = (
        tt["Unhealthy_Msgs"] / tt["Messages"] * 100
    )

    st.plotly_chart(
        px.line(
            tt,
            x="Temp_Bucket",
            y="Unhealthy_Rate_%",
            markers=True,
            labels={
                "Temp_Bucket": "Temperature (°C)",
                "Unhealthy_Rate_%": "Unhealthy messages (%)"
            }
        ),
        use_container_width=True
    )


# ==========================================
# TAB 3: RISK AND PREDICTION
# ==========================================

with tab3:

    st.subheader("Top 10 Riskiest Machines")

    top = devices.sort_values(
        "Downtime_Min",
        ascending=False
    ).head(10).copy()

    top["Machine"] = (
        top["Device Type"]
        + " ("
        + top["Device ID"].astype(str).str[:6]
        + ")"
    )

    top["Unhealthy_Rate_%"] = (
        top["Unhealthy_Msgs"] / top["Messages"] * 100
    ).round(1)

    st.plotly_chart(
        px.bar(
            top.sort_values("Downtime_Min"),
            x="Downtime_Min",
            y="Machine",
            color="Factory",
            orientation="h"
        ),
        use_container_width=True
    )

    st.dataframe(
        top[
            [
                "Machine",
                "Factory",
                "Downtime_Min",
                "Unhealthy_Rate_%"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Failure Risk Predictor (Machine Learning)")

    model = get_model(temps)

    # ---------- MODEL DIAGNOSTICS ----------

    st.subheader("Model Diagnostic")

    total = temps["Messages"].sum()
    unhealthy = temps["Unhealthy_Msgs"].sum()

    if total > 0:

        st.write("Total messages:", int(total))

        st.write(
            "Unhealthy messages:",
            int(unhealthy)
        )

        st.write(
            "Overall unhealthy rate:",
            f"{unhealthy / total * 100:.3f}%"
        )

    else:
        st.warning("No telemetry messages available.")

    st.write(
        "Temperature buckets:",
        temps["Temp_Bucket"].nunique()
    )

    st.write(
        "Device types:",
        temps["Device Type"].nunique()
    )

    # ---------- TEMPERATURE DATA INSPECTION ----------

    st.subheader("Temperature Data Inspection")

    st.write(
        "This table shows how healthy and unhealthy messages "
        "are distributed across device types and temperature ranges."
    )

    st.dataframe(
        temps.sort_values(
            ["Device Type", "Temp_Bucket"]
        ),
        use_container_width=True,
        hide_index=True
    )

    # ---------- PREDICTION TESTS ----------

    if model is None:

        st.warning(
            "Not enough healthy and unhealthy data to train a model."
        )

    else:

        test_temps = [
            float(temps["Temp_Bucket"].min()),
            float(temps["Temp_Bucket"].median()),
            float(temps["Temp_Bucket"].max())
        ]

        st.subheader("Prediction Checks")

        for device in model["types"]:

            predictions = model["predict"](
                device,
                test_temps
            )

            st.write("Device:", device)

            st.write(
                "Test temperatures:",
                test_temps
            )

            st.write(
                "Predicted probabilities:",
                [
                    round(float(p), 5)
                    for p in predictions
                ]
            )

        st.divider()

        # ---------- ORIGINAL PREDICTOR ----------

        st.caption(
            "Gradient Boosting model using device type "
            "and temperature to estimate unhealthy-message probability."
            + (
                f" Hold-out ROC AUC: {model['auc']:.2f}."
                if model["auc"] is not None
                else " ROC AUC unavailable."
            )
        )

        p1, p2 = st.columns(2)

        dtype = p1.selectbox(
            "Device type to test",
            model["types"],
            key="predict_type"
        )

        tmin = float(temps["Temp_Bucket"].min())
        tmax = float(temps["Temp_Bucket"].max() + 5)

        if tmin < tmax:

            temp = p2.slider(
                "Temperature (°C)",
                min_value=tmin,
                max_value=tmax,
                value=(tmin + tmax) / 2
            )

            prob = float(
                model["predict"](dtype, [temp])[0]
            )

            st.metric(
                "Predicted chance of an unhealthy message",
                f"{prob:.1%}"
            )

            grid = pd.Series(
                range(int(tmin), int(tmax) + 1),
                dtype=float
            )

            curve = pd.DataFrame({
                "Temperature": grid,
                "Risk": model["predict"](
                    dtype,
                    grid.values
                )
            })

            st.plotly_chart(
                px.line(
                    curve,
                    x="Temperature",
                    y="Risk",
                    labels={
                        "Risk": "Predicted unhealthy probability"
                    }
                ),
                use_container_width=True
            )


# ==========================================
# TAB 4: COST
# ==========================================

with tab4:

    st.subheader("Downtime Cost Estimate")

    cost = st.number_input(
        "Cost of one hour of downtime (Rs.)",
        min_value=0,
        value=50000,
        step=5000
    )

    cf = by_factory.copy()

    cf["Hours"] = cf["Downtime_Min"] / 60

    cf["Estimated_Loss_Rs"] = (
        cf["Hours"] * cost
    ).round(0)

    st.metric(
        "Total estimated loss (Rs.)",
        f"{int(cf['Estimated_Loss_Rs'].sum()):,}"
    )

    st.plotly_chart(
        px.bar(
            cf,
            x="Factory",
            y="Estimated_Loss_Rs"
        ),
        use_container_width=True
    )