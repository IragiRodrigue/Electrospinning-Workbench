# Electrospinning diameter predictor

Streamlit compares seven archived regressors for each of N236 and N294. The default is automatic selection on historical CV MAE for N236, which selects Extra Trees. Users can also select models manually and compare any combination across datasets.

## Selection and comparison

Choose N236 or N294 and the historical CV criterion. MAE and RMSE are minimized, and R² is maximized. The app ranks the seven models within that dataset and displays predictions for the same formulation, along with historical CV scores. Test metrics do not influence selection. The app does not infer which model is best for an individual new experiment.

Manual comparison supports any subset of the 14 archived models. For exactly two models, an optional weighted prediction uses a user-defined weight and has no historical validation score.

## Run storage and logs

Each submitted prediction saves the formulation, calculated descriptors, selected model, selection criterion and all displayed predictions and historical scores. A run ID is shown after a successful save. A page refresh does not create another run. Invalid submissions and prediction failures are recorded as events when the database is available.

The app uses SQLite in `local_runs.sqlite3` in the application directory. This file is excluded from Git. Set the optional `RUNS_DB_PATH` environment variable to use another file path.

Streamlit Cloud's local filesystem can be temporary. Runs may disappear when the app restarts or is redeployed. For durable SQLite storage, use a host with a persistent disk and point `RUNS_DB_PATH` to that disk. Back up the database regularly.

The application creates two tables, `prediction_runs` and `run_events`, on first use. The former stores a JSON payload as text with a UTC timestamp and run ID. The latter records event types, timestamps and associated run IDs when available. Database failures are reported in the app and application logs. No public run-history page is exposed.


The models are the archived 80/20 training models, with 188 N236 and 245 N294 training observations. N236 CV uses pooled training out-of-fold predictions. N294 CV uses fixed validation observations from the earlier cohort with later additions in training. Cross-dataset CV scores therefore have different protocols. Historical test sets have previously been inspected. Predictions require experimental verification. Chemical compatibility and feasibility are not assessed.

## Run locally

Use Python 3.12. From this folder run

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Streamlit Community Cloud

Put the contents of this folder, including `models` and `artifacts`, in a GitHub repository. Select `app.py` as the entrypoint if this folder is the repository root. Otherwise select `05_Application/Streamlit_Deploy/app.py`. Choose Python 3.12. The pinned dependencies match the archived model environment. Review institutional sharing rules before publishing model files.

## Refresh the archive

From the project root run `python 03_Code/export_streamlit_blend.py`. This copies the historical models and metrics without retraining. `python 03_Code/verify_streamlit_models.py` checks the exported models against the archived test predictions and requires the project data and openpyxl. The source metrics are in `04_Results/Manuscript_metrics_handoff/archived_regression_metrics_236_294.csv`.
