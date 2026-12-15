# Phase 8: SOC Dashboard (Streamlit)

## 1. Architecture

- `dashboard/app.py`: Main Streamlit application with sidebar navigation (`SOC Overview`, `Alert Monitoring`, `Threat Analytics`, `Incident Investigation`) and manual refresh.
- `dashboard/data_service.py`: Data-access layer reusing `src/alert_manager.py` and `src/database.py` without modifying or deleting existing databases.
- `dashboard/components.py`: KPI cards and Plotly visualizations.
- `dashboard/styles.py`: Dark SOC-inspired CSS.

## 2. Launching the Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

## 3. Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## 4. Limitations

- Local monitoring of stored simulation and offline inference alerts (`data/alerts/alerts.db`), not live production network traffic.
