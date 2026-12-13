# Daikibo Downtime Analysis

Interactive dashboard that analyses factory telemetry data to find which factory and device types cause the most downtime, and predicts which machines are at risk.

**Live app:** https://daikibo-downtime.streamlit.app

## Features
- **Overview:** downtime per factory and per device type, with a factory filter
- **Trends and temperature:** downtime over time (daily or hourly) and the temperature at which machines start failing
- **Risk and prediction:** top 10 riskiest machines, plus an exploratory machine-learning model (Logistic Regression) that estimates the probability of an unhealthy message based on device type and temperature. that predicts the chance of an unhealthy message from device type and temperature
- **Cost:** estimated financial loss from downtime, based on a cost per hour you enter
- Upload your own telemetry JSON to analyse it

## How downtime is calculated
Each unhealthy status message counts as 10 minutes of potential downtime.

## Key finding
Seiko had the most downtime, driven almost entirely by Laser Welders.

## Built with
Python, Pandas, Plotly, Scikit-learn, Streamlit

## Run locally
pip install -r requirements.txt
python -m streamlit run app.py

Built after completing the Deloitte Data Analytics Job Simulation (Forage).
