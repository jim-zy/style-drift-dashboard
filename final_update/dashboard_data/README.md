# Prepared dashboard data

These saved results support the Style Drift dashboard. All 132,653 accepted
complete chains are retained, with the same text identities and measurements.

- `chains.parquet`: chain metadata and T0–T3 text IDs.
- `texts.parquet/part-*.parquet`: exact passage text and text metadata, in two parts.
- `pair_scores.parquet/part-*.parquet`: saved similarity scores, in two parts.
- `semantic_coverage.parquet`: semantic token-limit and truncation information.
- `style_features.parquet`: the 27 saved linguistic features.
- `manifest/preparation.json`: accepted population and preparation provenance.
- Remaining JSON files: metric settings, feature definitions and completion metadata.
- `bundle.json`: file checksums, sizes, row counts and content verification.

Original texts and rewrites come from the project's Ship of Theseus corpus.
The preparation manifest retains source filenames and hashes. Feature and score
settings are preserved in their accompanying JSON files. Files are precomputed
research measurements; the app does not rerun generation, rewriting or models.

Logical tables can be files or directories. Read all ordered parts of a directory
as one table; individual parts are not separate samples or dataset splits.
