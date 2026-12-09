# NYC Subway Operations & Ridership Dashboard

Interactive Streamlit dashboard presenting operational reliability analysis, K-Means line segmentation, and monthly ridership forecasting for NYC MTA Subway lines.

## Views

- **Page 1 — Descriptive Operations View**: Network-wide KPIs, average extra delay ranking by line (APT + ATT), peak vs. off-peak Customer Journey Time Performance (CJTP) by division, K-Means operational line clustering (`k = 3`), and monthly ridership trajectories.
- **Page 2 — Predictive Ridership Projection**: System-wide monthly ridership forecasting comparing Holt-Winters Exponential Smoothing against a Seasonal Naïve baseline across full history and post-COVID recovery regimes, with 95% prediction intervals.

## Repository Structure

- `app.py` — Main Streamlit application
- `data/mta_cleaned_filtered.csv` — Cleaned NYC MTA Subway Customer Journey-Focused Metrics dataset
- `.streamlit/config.toml` — Light theme configuration
- `requirements.txt` — Python dependencies

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Live Hosting on Streamlit Community Cloud

GitHub hosts the source code; to publish a live web URL for this Python app:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Click **New app** and select repository `Kaolishi/metro-statistics-dashboard`, branch `main`, and main file path `app.py`.
3. Click **Deploy**.
