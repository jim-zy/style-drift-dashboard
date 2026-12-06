# Style Drift dashboard

Read-only Streamlit app for reading complete text chains and comparing their
saved measurements. Home opens two independent views: **Read texts** and
**Measurements**. Each view remembers its own choices when switching pages.

## Run locally

From the repository root:

```sh
cd final_update/dashboard
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --browser.gatherUsageStats=false --server.fileWatcherType=poll --server.runOnSave=true
```

If the environment is already installed, only the last command is needed.
Open the local URL printed by Streamlit.
The development command checks for file changes and reloads the app automatically.
If an older server is still showing outdated UI, stop it and restart with this command.

## Read texts

1. Open **Read texts** and choose a dataset, original source, and paraphraser setting.
2. Search/select a document key, or click **Random chain**. Random selection
   uses the current dataset, source, and setting and picks a different key
   when more than one is available.
3. Read T0 on the left and T1 on the right. Hover near the right card's right
   edge to reveal the next arrow (T2, then T3); hover near its left edge to go
   back. Navigation stops at T1 and T3. Keyboard focus reveals the arrows,
   and touch screens show available arrows continuously.

Each pane scrolls independently. Text is displayed literally in full, including
punctuation, whitespace, and HTML-like content. The navigation stays fixed while
the rewrite scrolls. Changing a document starts at T1; changing the dataset,
source, or setting clears the document choice. Ordinary navigation never
randomizes the chain. This view loads passages only; changing its chain does not
change the measurement selection.

Every selectable chain must contain exactly one T0, T1, T2, and T3 passage,
and all four must contain non-whitespace text. Manual and random selection use
the same validated chain catalog. T0 belongs to the selected document's original
source and can be shared across its accepted paraphraser settings. A valid
branch does not make other settings for that key selectable.

## Measurements

Measurements has two screens: **Select data** and **View plots**. Filters and
the chain table stay on the first screen; plots have their own full-width page.

1. Filter datasets, T0 authors and paraphrasers. Each filter supports
   multiple choices and an **All** shortcut. Empty filters match no chains.
2. Search document keys and tick individual chains in the paginated table, or
   choose **Add all matching** to add the entire filtered result across all pages.
   Every row shows the full identity: dataset, T0 author, paraphraser setting and
   document key. A shared key alone does not identify a chain.
3. Use **Review selected** to inspect selections across filters. Filtering and
   paging preserve the draft selection; **Clear selection** clears that draft.
4. Choose **Update plot** to apply the draft and open **View plots**. The results
   page shows the applied chain count and expandable selection details.
5. Use **Edit selection** to return to your filters, checked chains and table
   page. **View current plot** reopens the saved result without recalculating.
   Draft changes do not affect that result until Update plot is used. Updating
   an empty selection clears the result and stays on Select data.

For a whole dataset, choose it with all authors and conditions, then add all
matches. Choose all datasets as well to include all seven. The selection summary
shows the chain count and its dataset, author and condition scope, including how
many selected chains fall outside the current filters.

On View plots, switch between **Similarity metrics** and **27-feature changes**.
Only the active view is displayed. Both use the applied selection. Inside
27-feature changes, choose **Compare paraphrasers**, **Compare datasets** or
**Compare T0 authors**.

Under Similarity metrics, choose any combination of **BLEU**, **ROUGE-L**, **BERTScore** and **SBERT**.
All four are selected initially. One metric fills the available width; two to
four metrics appear as separate panels in a two-column grid. Clear the choices
to hide the plots. Each panel contains one T0–T3 line, and each
point compares a chain's stage with its own T0. One chain shows its saved values;
multiple chains show the mean with equal weight per chain, not per dataset.
BLEU uses native 0–100 units, ROUGE-L and BERTScore use F1, and SBERT uses cosine
similarity. Saved self-scores and negative BERTScore values are preserved.

If a chain is missing any stage's score for a metric, that chain is excluded from
that metric at all four stages. The panel reports the eligible count so the same
chains contribute throughout the line. Missing values are never zero. Semantic
coverage notes count comparisons where either T0 or the candidate was truncated;
unknown coverage remains explicit. Switching metrics reuses the applied result.
The plot view, selection controls and metric choices survive screen changes and visits
to Home or Read texts. A failed update stays on Select data; changed exports
return there for a fresh update instead of showing outdated plots.

**Compare paraphrasers** shows a separate heatmap for each selected paraphraser.
One fills the page width; multiple heatmaps appear in two columns. Every panel
uses the same 27 feature rows and T0–T3 columns, grouped into POS frequencies,
dependency structure, sentence length and lexical style. Dipper and Pegasus
settings remain separate.

Panels compare the same original texts. Within the applied selection, match
dataset + T0 author + document key + T0 identity across all selected paraphrasers.
An original contributes only when its chain was selected for every compared
paraphraser. The page reports matched originals and selected chains left out;
it never adds unselected chains. If there are no shared originals, it explains
how to select matching chains. One paraphraser uses its selected originals.
To examine a particular source, select one dataset and one T0 author first.
When multiple datasets are selected, this mode labels them as pooled.

Each cell is the mean signed change from its own T0 divided by the feature's
fixed reference standard deviation. Reference scales use unique T0 text IDs
across the whole accepted bundle (population SD, `ddof=0`), so shared originals
across paraphrasers are counted once. Scales do not change with the selection.
For each feature, an original must have finite values at all four stages in
every compared paraphraser; the eligible originals are identical across panels
and stages. Each eligible original has equal weight within each panel.

**Compare datasets** shows one full-width heatmap: 27 feature rows by the applied
datasets. Choose one applied paraphraser and a rewrite stage, **T1**, **T2** or
**T3** (initially T3). Every cell compares that stage with its own T0. Each dataset
uses the selected chains for that paraphraser; document keys are not matched
across datasets, and availability under other paraphrasers does not exclude a
chain. A feature uses only chains with all four finite values, keeping its
cohort fixed as the stage selector changes. Each chain has equal weight within
its dataset. Counts are shown per dataset; a dataset with no selected chains
for the chosen paraphraser remains a gray column.

For a controlled first comparison, select all datasets and **Human** as the T0
author on Select data, then add the matching chains and Update plot. The existing
author filter also supports individual machine authors. Multiple selected T0
authors are explicitly labelled pooled; the app does not change that selection
automatically. The comparison mode, paraphraser and stage survive navigation.
Changing the displayed paraphraser or stage reuses cached aggregates.

**Compare T0 authors** shows one full-width heatmap: 27 feature rows by the
applied T0 authors, with Human first. Choose one applied paraphraser and T1, T2
or T3 (initially T3). **Dataset scope** offers all selected datasets together
or one selected dataset, without changing the applied selection. Each author
column averages its selected chains' changes from their own T0; it does not
compare raw T0 author profiles. All six machine sources remain separate.

Every eligible chain has equal weight. Pooling datasets therefore gives larger
selected groups more weight, rather than averaging dataset means equally.
Authors can have different dataset mixtures; the pooled caption makes this
explicit and the scope control allows a comparison within one dataset. No
document keys or T0 identities are matched across authors, and no unselected
chains are added. Each feature uses a fixed eligible cohort with finite values
at all four stages. The applied author columns remain in place even when a
chosen paraphraser or dataset has no selected chains for an author; those
columns are gray. One selected author still produces a one-column heatmap.

Show selected counts per author above the heatmap and eligible counts in cell hovers.
Prepare each dataset scope on first use, then cache all its author/paraphraser/
stage summaries. Changing paraphraser or stage, or returning to an already
prepared scope, reuses those summaries. The three controls survive navigation;
an unavailable paraphraser resets to the first available choice and an
unavailable dataset scope resets to all selected datasets after Update plot.

Blue means a decrease; red means an increase. Near zero can mean little change
or opposing changes within that paraphraser that balance out. Colors use the
same fixed ±2 reference SD range in all three modes, every panel and selection, saturating beyond
that range. Cell hovers show the feature, its stage/dataset/author column,
availability, exact signed change, percentages increasing/decreasing/unchanged
and eligible chain count. Hover over any of the 27 row labels for the full
feature name, a plain-language explanation and a tiny example. The label hovers
explain the linguistic concept rather than the calculation or library. Exact
saved definitions and units remain in the chart data. Raw means, change magnitudes,
reference statistics and dataset count breakdowns remain in the chart data
available through **Show data**. Missing values and zero reference scales
appear gray. The profile includes vocabulary as well as grammar features.

These are observed change patterns, not predicted paraphraser labels. Different
group averages do not establish that individual examples can be identified.
The changes require T0; identifying a paraphraser from a rewrite alone would
require a separate evaluation.

## Data and loading

The default is the committed `final_update/dashboard_data` bundle. Its text and
score tables each have two Parquet parts; the other tables remain single files.
All files are below 100,000,000 bytes, and every accepted chain is retained.
Set `APP_DATA_DIR` in the environment or repository `.env` to use another export.
Without the bundle, the app falls back to the historical local export at
`final_update/outputs/app_data/complete_chains_2026-11-07`.
The app never changes the prepared tables or falls back to raw corpus files.

The reader validates and caches one dataset's catalog and passages. Its browser
receives key choices and only the two visible passages. The measurement view
loads a metadata-only chain catalog, then scans the saved baseline scores and
semantic coverage only when **Update plot** is used. It checks stage IDs, hashes
and export settings, excludes adjacent-stage rows, and caches the small aggregate
result. Opening 27-feature changes lazily loads and validates the saved numeric
feature table and computes the fixed reference scales. These stay cached per
export. Each comparison mode prepares its own small aggregate on first use for
an applied selection, then reuses it. Author mode caches each dataset scope on
first use. Update plot clears all aggregate caches;
mode, paraphraser and stage switches do not reload features. A changed style
export reloads its feature cache on the next visit.
No full passages, embedding arrays or extraction caches are loaded for either
plot view, and no models or training run. Catalog/score export changes invalidate
the applied result and require an explicit plot update. Unavailable style files
show an error in the heatmap view without disabling similarity panels.

Reads use projected columns and bounded batches across single Parquet files or
ordered part directories. Part names, sizes and modification times participate
in cache invalidation. Splitting files does not change the comparison population.
The historical local timings below describe the original export; they are not
cloud performance measurements.

Reads also support exports stored as a single large Parquet row group. The November 29 check across all **132,653 chains**
loaded the catalog in **1.07 seconds** with **93.2 MiB** retained, and aggregated
the saved scores in **3.64 seconds**. Peak process memory was about **780 MiB**.
These local checks used a warm filesystem cache and exclude rendering; they are
not cold-start guarantees. See
`../outputs/dashboard_group_selection_check_2026-11-29.json`.

The initial December 2 pooled-heatmap check used **19,341 unique T0 references**. Loading the
saved feature population took **1.45 seconds** and aggregating all 132,653 chains
took **0.47 seconds**. Every feature had all chains eligible. The retained numeric
table and text index used about **132.8 MiB**; the standalone check peaked at
**959 MiB** process memory. These timings also exclude rendering and do not
represent a cold start. The comparison renders 108 plotted cells per paraphraser,
at most 756 for all seven settings, from the same saved feature population.
Dataset mode renders at most 189 cells (27 features by seven datasets), with
all stages and applied paraphrasers cached for immediate switching.

The matched-paraphraser check retained **16,674 originals** across all seven
settings (**116,718 compared chains**), leaving 15,935 selected chains outside
that comparison. XSum alone retained **3,003 originals** and 21,021 chains.
Aggregation took **0.61 seconds** for all datasets and **0.18 seconds** for XSum;
all 27 features were available for every matched original. These are local
read-only checks, excluding chart rendering.

The dataset comparison check used all **132,653 chains** and produced **5,292
cached aggregate cells** (seven datasets × seven settings × 27 features × four
stages) in **0.77 seconds**. Every group had all features available. The displayed
chart selects one paraphraser and stage from those cells. Its counts can differ
from matched-paraphraser mode because it retains a group's selected originals
even when another paraphraser has no corresponding selected chain.

The December 3 T0-author check used all **132,653 chains**. Its pooled summary
produced **5,292 cells** in **1.11 seconds**; the XSum scope used **22,363 chains**
and took **0.58 seconds**. Loading the catalog and feature population took
**2.33 seconds** in the same process. All 27 features were available, every
T0 change was zero, and a Human/ChatGPT group was checked against direct paired
feature subtraction in both scopes. These local timings exclude rendering.
Only 189 cells are displayed for one paraphraser/stage across seven authors.

## Components

- `app.py`: Home navigation and independent, persistent page choices.
- `components.py`: reader selection, passage cache and stage navigation.
- `chains.py`: shared chain identity, metadata choices, and exact T0–T3 lookup.
- `reader.css`: hover navigation scoped to the rewrite card.
- `prepared.py`: prepared-table loading, identity checks, and complete-chain
  validation before selection.
- `measurement_view.py`: selection/results screen navigation, persistent filters,
  paginated selection, draft/apply controls and cached plot results.
- `cohorts.py`: metadata catalog validation and equal-chain score aggregation.
- `style_cohorts.py`: saved feature validation, fixed reference scales, matched
  originals across paraphrasers, separate dataset summaries and T0-author
  summaries within pooled or individual dataset scopes.
- `feature_heatmap.py`: paraphraser panels, dataset and T0-author heatmaps with
  the same signed color scale, compact cell hovers and feature definitions on
  the row labels.
- `measurements.py`: reusable dataset measurement helper; not the active reader
  or measurement-page loading flow.
- `parquet_io.py`: projected, bounded-batch Parquet reads shared by both loaders.
- `trajectory.py`: metric multiselect, separate T0–T3 panels and per-metric
  semantic coverage notes.
- `data.py`: raw corpus reader retained for independent checks; the app entry
  point does not use it to load passages.

## Checks

Tests cover reader identity and literal text, independent page selections,
selection/results navigation, draft/apply behavior, selections across pages and filters, bounded reads, cache
invalidation, saved-score pairing, matched original cohorts, fixed eligible cohorts, exact plotted values
and semantic coverage.

From the repository root, with the dashboard environment installed:

```sh
final_update/dashboard/.venv/bin/python -m unittest discover -s final_update/dashboard/tests -v
```
