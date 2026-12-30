# AP Railway Delay Prediction — Render Deployment

## Features
- AP-only scheduled stop selection.
- Arrival delay estimate in minutes.
- Departure delay estimate in minutes.
- Probability of arrival delay exceeding 15 minutes.
- Scheduled AP route stop table.

## Local run
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Render deployment
This project includes `render.yaml` (Render Blueprint).
1. Push the entire project folder to a GitHub repository.
2. In Render, choose New > Blueprint and connect the repository.
3. Render reads `render.yaml`; review the service settings and deploy.
Alternatively create a Web Service manually:
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`
- Health check path: `/_stcore/health`

## Important data-quality note
The uploaded `dep_delay` column is exactly equal to `arr_delay` in every training and test row. A separate departure-delay target was therefore reconstructed from `sch_dep` and `act_dep` clock times using a modulo-24-hour difference. Six training rows with stored delays above 24 hours were excluded from departure-regressor fitting because clock-only values cannot recover multi-day elapsed delay. The departure estimate is provisional until genuine actual departure timestamps (including date) are obtained.

## Scope and limitations
- AP station target rows only.
- Historical data covers September 2024 only.
- Previous-stop features refer to the previous AP stop, which may skip non-AP stops.
- Not connected to NTES or any live railway feed.
