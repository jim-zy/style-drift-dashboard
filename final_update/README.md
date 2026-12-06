# Style Drift dashboard

This repository includes the Streamlit dashboard and the prepared data it needs.
It contains all **132,653 accepted complete T0–T3 chains** across seven datasets,
seven original sources and seven rewriting conditions.

## Run

Use Python 3.12 or newer. From the repository root:

```sh
python -m pip install -r final_update/dashboard/requirements.txt
python -m streamlit run final_update/dashboard/app.py
```

The app uses `final_update/dashboard_data` automatically. Set `APP_DATA_DIR`
to an absolute path to use a different prepared export. No raw corpus, model
weights, extraction caches, API keys or GPU are required.

The text reader displays the full original and its rewrites. Measurements use
saved BLEU, ROUGE-L, BERTScore, SBERT and 27 linguistic features. See
`dashboard/README.md` for the controls and the comparison definitions.

## Included data

`dashboard_data` contains only the five runtime tables and their metadata.
`texts.parquet` and `pair_scores.parquet` are directories containing two ordered
Parquet parts each. The other three tables remain single files. There are seven
Parquet files in total, and every file is below **100,000,000 bytes**.

The total data bundle is about **394 MB**; the largest part is about **70.5 MB**.
`dashboard_data/bundle.json` records row counts, file sizes and SHA-256 checksums.
Repackaging preserves every original row and value; it does not recompute any
features or scores. Machine-specific paths in copied JSON metadata are replaced
with portable paths or source filenames. The original local export is unchanged.

To rebuild the same layout from a complete local export:

```sh
python final_update/dashboard/package_data.py SOURCE_EXPORT NEW_OUTPUT_DIRECTORY
```

The command refuses to overwrite an existing output directory and checks logical
table contents after splitting. Extraction outputs and local environments remain
excluded from Git.

## Deployment

Streamlit entry point: `final_update/dashboard/app.py`.
Dependencies: `final_update/dashboard/requirements.txt`.
The data is already committed, so a GitHub Release or startup download is not
required. On Streamlit Community Cloud, select `jim-zy/style-drift-dashboard`,
branch `main`, and Python `3.14`. Grant Streamlit access to this private repository.

This upload retains the current per-session caching. Splitting files satisfies
GitHub's file-size limit; it does not establish a new memory or concurrency limit.

## Verify

```sh
python -m unittest discover -s final_update/dashboard/tests -v
```

The upload was checked on December 6, 2026: all 153 tests passed. Using all
132,653 chains, similarity scores, coverage and all three heatmap comparison
outputs matched the original export exactly. All bundle file checksums and
the under-100-MB file limit passed.
