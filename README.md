# Style Drift dashboard

Browse original texts and three rounds of rewriting, then compare saved
similarity scores and linguistic feature changes. The app includes 132,653
complete chains across seven datasets, seven original sources and seven
paraphraser settings.

## Deploy on Streamlit Community Cloud

Give Streamlit access to this private repository, then use:

- Repository: `jim-zy/style-drift-dashboard`
- Branch: `main`
- Main file path: `final_update/dashboard/app.py`
- Python version: `3.14` (the tested version)

Dependencies are in `final_update/dashboard/requirements.txt`. The app finds
the committed data automatically. No release, startup download, API keys or
model installation is needed.

## Run locally

From the repository root, with Python 3.14:

```sh
python -m pip install -r final_update/dashboard/requirements.txt
python -m streamlit run final_update/dashboard/app.py
```

## Contents

- `final_update/dashboard`: app source, controls, documentation and tests.
- `final_update/dashboard_data`: prepared passages, measurements and metadata.

The data bundle is about 394 MB in seven Parquet files, each below 100 MB.
The largest file is about 70.5 MB. Tables split into two parts are read together;
the split does not remove any texts or change any measurements.

The app displays previously computed results. It does not rerun text generation,
feature extraction or semantic scoring.

## Verification

```sh
python -m unittest discover -s final_update/dashboard/tests -v
```

The standalone copy passes 153 tests. Bundle checksums are recorded in
`final_update/dashboard_data/bundle.json`.
