import json
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Daikibo Downtime Analysis", layout="wide")
st.title("Daikibo Downtime Analysis")
st.caption("Each unhealthy message counts as 10 minutes of potential downtime.")


@st.cache_data
def summarise_json(raw: bytes) -> pd.DataFrame:
    df = pd.json_normalize(json.loads(raw))
    df = df.rename(columns={
        "deviceType": "Device Type",
        "location.factory": "Factory",
        "data.status": "Status",
    })
    df["Unhealthy"] = (df["Status"].str.lower() == "unhealthy") * 10
    return (
        df.groupby(["Factory", "Device Type"], as_index=False)
        .agg(Messages=("Status", "size"), Unhealthy=("Unhealthy", "sum"))
    )


uploaded = st.file_uploader("Upload your own telemetry JSON (optional)", type="json")
if uploaded is not None:
    data = summarise_json(uploaded.read())
    st.success("Showing your uploaded file.")
else:
    try:
        data = pd.read_csv("demo_summary.csv")
        st.info("Showing the Daikibo demo data. Upload your own telemetry JSON above to analyse it.")
    except FileNotFoundError:
        st.warning("Upload a telemetry JSON file to begin.")
        st.stop()

by_factory = data.groupby("Factory", as_index=False)["Unhealthy"].sum().sort_values("Unhealthy", ascending=False)
worst = by_factory.iloc[0]

c1, c2, c3 = st.columns(3)
c1.metric("Total messages", f"{int(data['Messages'].sum()):,}")
c2.metric("Total downtime (min)", f"{int(data['Unhealthy'].sum()):,}")
c3.metric("Worst factory", worst["Factory"], f"{int(worst['Unhealthy']):,} min")

left, right = st.columns(2)

with left:
    st.subheader("Down Time per Factory")
    st.plotly_chart(px.bar(by_factory, x="Factory", y="Unhealthy"), use_container_width=True)

with right:
    choice = st.selectbox("Filter by factory", ["All factories"] + by_factory["Factory"].tolist())
    sub = data if choice == "All factories" else data[data["Factory"] == choice]
    by_device = sub.groupby("Device Type", as_index=False)["Unhealthy"].sum().sort_values("Unhealthy", ascending=False)
    st.subheader(f"Down Time per Device Type ({choice})")
    st.plotly_chart(px.bar(by_device, x="Device Type", y="Unhealthy"), use_container_width=True)