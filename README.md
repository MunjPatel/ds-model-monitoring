# Production Model Health Monitor

Prediction logging, delayed-outcome joins, rolling AUC/Brier, feature and score PSI monitors, YAML alerts, and an incident postmortem under injected drift.

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Committed artifacts under `outputs/` power the demo dashboard.

## Live demo

[https://ds-model-monitoring.streamlit.app/](https://ds-model-monitoring.streamlit.app/)
