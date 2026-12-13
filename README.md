# Daikibo Downtime Analysis

Interactive dashboard that analyses factory telemetry data to find which factory and device types cause the most downtime.

**Live app:** https://daikibo-downtime.streamlit.app

## Features
- Downtime per factory and per device type
- Factory filter that updates the device chart
- Summary metrics: total messages, total downtime, worst factory
- Upload your own telemetry JSON to analyse it

## How downtime is calculated
Each unhealthy status message counts as 10 minutes of potential downtime.

## Key finding
Seiko had the most downtime, driven almost entirely by Laser Welders.

## Built with
Python, Pandas, Plotly, Streamlit

Built after completing the Deloitte Data Analytics Job Simulation (Forage).
