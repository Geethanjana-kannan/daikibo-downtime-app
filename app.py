import json
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Daikibo Downtime Analysis", layout="wide")
st.title("Daikibo Downtime Analysis")
st.caption("Each unhealthy message counts as 10 minutes of potential downtime.")


@st.cache_data
def load(raw: bytes) -> pd.DataFrame:
    df = pd.json_normalize(json.loads(raw))
    df = df.rename(columns={
        "deviceType": "Device Type",
        "location.factory": "Factory",
        "data.status": "Status",
        "data.temperature": "Temperature",
    })
    df["Unhealthy"] = (df["Status"].str.lower() == "unhealthy") * 10
    return df


uploaded = st.file_uploader("Upload telemetry JSON (e.g. daikibo-telemetry-data.json)", type="json")
if uploaded is None:
    try:
        with open("daikibo-telemetry-data.json", "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        st.info("Upload the telemetry JSON file to begin.")
        st.stop()
else:
    raw = uploaded.read()

df = load(raw)

by_factory = df.groupby("Factory", as_index=False)["Unhealthy"].sum().sort_values("Unhealthy", ascending=False)
worst = by_factory.iloc[0]

c1, c2, c3 = st.columns(3)
c1.metric("Total messages", f"{len(df):,}")
c2.metric("Total downtime (min)", f"{int(df['Unhealthy'].sum()):,}")
c3.metric("Worst factory", worst["Factory"], f"{int(worst['Unhealthy']):,} min")

left, right = st.columns(2)

with left:
    st.subheader("Down Time per Factory")
    st.plotly_chart(px.bar(by_factory, x="Factory", y="Unhealthy"), use_container_width=True)

with right:
    choice = st.selectbox("Filter by factory", ["All factories"] + by_factory["Factory"].tolist())
    sub = df if choice == "All factories" else df[df["Factory"] == choice]
    by_device = sub.groupby("Device Type", as_index=False)["Unhealthy"].sum().sort_values("Unhealthy", ascending=False)
    st.subheader(f"Down Time per Device Type ({choice})")
    st.plotly_chart(px.bar(by_device, x="Device Type", y="Unhealthy"), use_container_width=True)