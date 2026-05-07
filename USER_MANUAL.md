# User Manual

**SEO Ranking Predictor & Recommendation System**
NETS 1500 final project — Rahil Patel & Ayush Tripathi

This manual describes how to install, run, and use the program. The
deliverable is a Streamlit dashboard with seven tabs that wraps the full
ML pipeline (scraping, feature engineering, modeling, recommendations).
Screenshots throughout show the dashboard running on a live demo URL
(`https://react.dev/learn/state-a-components-memory`).

---

## 1. Installation

### 1.1 Prerequisites

- Python 3.11 (tested on macOS / Linux; Apple Silicon works)
- Git
- An internet connection (only required when scoring **live** URLs in the
  Predict tab; everything else runs from committed artefacts)

### 1.2 Clone and install

```bash
git clone <repo-url>
cd AI-Driven-SEO-Optimization-and-Visibility-Prediction-System
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1.3 Optional — `.env` for re-running the data pipeline

The repo ships with a fully-trained corpus (`data/processed/features.csv`),
trained models (`models/*.joblib`, `models/mlp_checkpoint.pt`), and saved
metrics, so you can launch the dashboard immediately. You only need API
keys if you want to re-scrape pages and re-fetch SERP labels:

```bash
cp .env.example .env
# Then add ONE of the following to .env:
#   BRAVE_SEARCH_KEY=...   # https://brave.com/search/api/  (free tier preferred)
#   SERPAPI_KEY=...        # https://serpapi.com            (free tier fallback)
```

---

## 2. Launching the dashboard

From the project root, with the virtual environment active:

```bash
make dashboard
```

or equivalently:

```bash
streamlit run src/dashboard/app.py
```

Streamlit prints a local URL (default `http://localhost:8501`) and opens
it in your browser. To stop the dashboard, press **Ctrl+C** in the
terminal.

The left sidebar lists the seven tabs (`Predict`, `EDA`, `Graph`,
`Models`, `Recommendations`, `What-if`, `About`) and shows live corpus
stats (rows, domains, authors). The remaining sections of this manual
walk through each tab.

---

## 3. Predict tab — live URL scoring

The Predict tab is the headline feature: paste any developer-doc URL and
the system scrapes the page, extracts the same 72 features the models
were trained on, and runs every loaded model.

![Predict tab — live URL scoring](assets/screenshots/prediction.png)

### 3.1 Inputs

| Field | What it does |
|-------|--------------|
| **Page URL** | Any reachable HTTP(S) URL. The page is fetched, parsed, and featurised on-the-fly. |
| **Topic query (override)** | Optional. The auto-derived query is parsed from the page's `<title>` element. If that string is misleading (e.g. just a version number, or boilerplate "Documentation"), type the search intent you actually want to evaluate against. |
| **Scrape & predict** button | Triggers a full live scrape + predict. |
| **Apply query** button | Re-featurises the *most recently scraped* page with a new query string (no second HTTP fetch). Useful for trying multiple queries against the same page. |

### 3.2 Outputs

The blue banner echoes the URL, the query that was actually used, and
the source ("live" for live scrapes, "demo (fallback)" if a fallback
sample is shown).

Below the banner, a card per loaded model shows that model's
**`P(top-10)`** — the probability the model assigns to the page ranking
in Google's top 10 organic results for the topic query:

| Card | What it shows |
|------|---------------|
| `LOGREG · P(TOP-10)` | Logistic Regression probability |
| `MLP · P(TOP-10)` | PyTorch MLP probability |
| `RANDOM_FOREST · P(TOP-10)` | Random Forest probability (winner of the held-out sweep) |
| `XGBOOST · P(TOP-10)` | XGBoost probability |

A one-line summary below the cards reports the top model's verdict
("Top model says: 82.5% chance of top-10."). A horizontal bar
visualises model agreement.

### 3.3 Per-prediction SHAP attribution

Below the probability cards, a SHAP attribution panel breaks down what
pushed *this specific prediction* up or down, computed via
`shap.TreeExplainer` on the XGBoost model:

![Per-prediction SHAP attribution panel](assets/screenshots/SHAP.png)

Each bar is one feature; green is positive contribution to the
top-10 score, red is negative. In the screenshot above:

- `out_degree` (+0.560), `title_length` (+0.463), `tfidf_example`
  (+0.457), `tfidf_react` (+0.312), and `in_degree` (+0.250) are
  pushing the score *up*.
- `keyword_density` (−0.506) and `tfidf_using` (−0.236) are pulling
  it *down*.

The takeaway lands directly in the Recommendations tab — the rule
suggestions are re-ranked by these SHAP magnitudes so the top
recommendation is the one with the largest predicted lift on this
specific page.

### 3.4 Error handling

- **Empty URL** → warning, no fetch attempted.
- **Network error / timeout / non-200** → an error message is shown and
  no placeholder scores are emitted. Try again with another URL.
- **No graph signal for live pages** → the live page is not in the
  training link graph, so its true PageRank / HITS / degree are
  unknown. The dashboard fills these features with the corpus
  **median** (not zero) so the live page is neither rewarded nor
  penalised on signals it cannot supply.

---

## 4. EDA tab — exploratory data analysis

The EDA tab summarises the dataset every modelling decision was made
against.

![EDA tab — class balance and per-domain coverage](assets/screenshots/EDA.png)

### 4.1 Header strip

Four metric cards summarise the active corpus:

- **Pages (rows)** — total rows. With the augmented dataset active
  (`features_balanced.csv` / `features_augmented.csv`) this can be much
  larger than the unique URL count; in the screenshot it reads
  **51,880 rows** drawn from **1,297 unique URLs** via per-class
  bootstrap with σ = 2 % Gaussian jitter on numeric columns.
- **Top-10 rate** — fraction of rows with `is_top_10 == 1` (50.4 % in
  the screenshot — class-balanced after oversampling).
- **Domains** — number of distinct host domains represented.
- **Features** — count of numeric model inputs (72).

### 4.2 Class balance and domain mix

The first panel shows two side-by-side bar charts:

- **Class balance** — a head-to-head comparison of "Not top-10" vs
  "Top-10" row counts. Justifies the use of imbalance-aware metrics
  (F1, PR-AUC) rather than raw accuracy.
- **Pages by domain** — per-domain row counts split by class
  (Top-10 vs Not top-10). Shows whether class skew is driven by a
  specific domain.

### 4.3 Other panels (scroll down)

Below the screenshot region the EDA tab also exposes (interactive
controls, scroll to use):

- **Top features by correlation** with the target — bar chart.
- **Distribution explorer** — pick any numeric feature; renders a
  histogram and a class-conditional box plot with 98th-percentile
  x-range clipping (visualisation only, never mutates the data).
- **Correlation heatmap** — top 15 features by absolute Pearson with
  the target.
- **Two-feature scatter** — pick X / Y / colour-by from any feature,
  inspect class separation.

---

## 5. Graph tab — link-graph analysis

The Graph tab visualises the page-to-page link graph computed by
`src/graph/build_graph.py` and the centrality features merged back
into the feature matrix by `src/graph/graph_features.py`.

![Graph tab — URL hierarchy network](assets/screenshots/graph.png)

### 5.1 URL hierarchy network

A force-directed layout of nodes (pages) and edges (outbound links
between scraped pages). Visual encodings:

| Visual | Meaning |
|--------|---------|
| Node size | PageRank — bigger = more authoritative within the corpus |
| Indigo fill | Page is in the Google top-10 for its topic query (`is_top_10 == 1`) |
| Pink/accent fill | Root domain page (entry point for a domain crawl) |
| Light grey | Other pages in the corpus |
| Edge | An outbound link from one scraped page to another |

The **Max nodes shown** slider (top of the panel) caps the rendered
graph at 20–120 nodes for readability — large corpora otherwise
visualise as a hairball. The slider only affects rendering; PageRank,
HITS, and degree features are always computed on the full graph.

### 5.2 Top pages by PageRank

A sortable table beneath the network lists the highest-authority
pages, with columns `url`, `domain`, `pagerank`, `in_degree`,
`out_degree`, and `is_top_10`. These are the corpus's "link magnets" —
the pages that other scraped pages link to most heavily.

### 5.3 Other panels (scroll down)

- **PageRank distribution** — histogram of the per-page PageRank
  scores; shows the heavy-tailed shape that motivated the no-transform
  decision documented in `MODELING_DECISIONS.md`.
- **In/out-degree scatter** — class-coloured.
- **HITS hub vs authority** — point size proportional to PageRank.

---

## 6. Models tab — held-out evaluation

The Models tab is where the four-model sweep is presented end-to-end.

![Models tab — held-out test metrics and comparison bar](assets/screenshots/models.png)

### 6.1 Held-out test metrics

The single source of truth for "which model wins". All four models
(`logreg`, `mlp`, `random_forest`, `xgboost`) are evaluated on the
**same** stratified 80/20 hold-out (`random_state=42`,
`n_test = 260`, `n_pos_test = 131`):

| Model | F1 | ROC-AUC | PR-AUC | Precision | Recall |
|-------|------|---------|--------|-----------|--------|
| logreg | 0.871 | 0.929 | 0.920 | 0.865 | 0.878 |
| mlp | 0.608 | 0.713 | 0.705 | 0.937 | 0.450 |
| **random_forest** | **0.902** | **0.956** | **0.949** | **0.895** | **0.908** |
| xgboost | 0.885 | 0.950 | 0.936 | 0.891 | 0.878 |

Selection rule (locked before the run): F1 first, PR-AUC as the
tiebreaker. **Winner: Random Forest.**

### 6.2 Comparison bar chart

The grouped bar chart underneath the table renders F1, ROC-AUC, and
PR-AUC side-by-side per model — same numbers as the table, intended
for visual comparison at a glance.

### 6.3 Other panels (scroll down)

- **ROC and PR curves** — regenerated live from the saved estimators
  on the same 80/20 hold-out, so the curves match the table by
  construction.
- **Confusion matrices** — full 2×2 per model.
- **Feature importance** — split-gain importance for tree models;
  signed coefficient magnitude (after `StandardScaler`) for Logistic
  Regression. Top-15 per model.

---

## 7. Recommendations tab — actionable suggestions

The Recommendations tab is the Predict tab's downstream payoff: the
SHAP attribution from §3.3 is consumed here to re-rank rule-based SEO
suggestions by how much each one would lift the predicted probability
for the page in question.

![Recommendations tab — actionable suggestions](assets/screenshots/recommendations.png)

### 7.1 How suggestions are produced

A hybrid of:

1. **Hard-coded SEO rules** — title length 30–60 chars, ≥ 2 H2s,
   alt-text coverage ≥ 80 %, meta description length 120–160 chars,
   keyword in title, keyword density ≥ 0.5 %, etc.
2. **SHAP re-ranking** — the rules that fire are sorted by the
   absolute SHAP attribution of the corresponding feature, so the top
   suggestion is the one with the largest predicted lift on this
   specific page.
3. **Padding** — if fewer than three rules fire, generic best-practice
   suggestions are appended so the panel always has something concrete
   to act on.

### 7.2 Cards

Each card has:

- A **feature pill** (e.g. `has_meta_description`, `internal_link_count`,
  `word_count`) — the underlying model feature the suggestion targets.
- A **bold action verb sentence** — what to actually change.
- A **one-line "why"** — the SEO mechanism behind the rule.

In the screenshot, the three top suggestions for the React page are:

1. **`has_meta_description`** — *Add a meta description (120-160 chars).*
   Pages without meta descriptions cede snippet control to Google.
2. **`internal_link_count`** — *Add internal links to topically-related
   pages on your site.* Internal links concentrate PageRank on
   important pages.
3. **`word_count`** — *Increase content depth — explore subtopics with
   subheadings.* Longer, well-structured content tends to rank higher.

---

## 8. What-if tab — counterfactual simulator

The What-if tab is a slider-driven counterfactual: nudge a feature in
either direction and watch every loaded model's predicted probability
move with a delta vs. the original prediction.

![What-if tab — counterfactual sliders](assets/screenshots/whatif.png)

### 8.1 Available sliders

Eight high-leverage features can be modified live:

| Slider | Range | Original (in screenshot) |
|--------|-------|--------------------------|
| Title length (chars) | 0 – 120 | 35 |
| Keyword density | 0.00 – 0.05 | 0.02 |
| Meta description length (chars) | 0 – 250 | 0 |
| Internal links | 0 – 200 | 85 |
| H2 headers | 0 – 30 | 7 |
| Word count | 100 – 6000 | 3201 |
| Alt-text coverage | 0.00 – 1.00 | 1.00 |
| Keyword in title (0/1) | 0 – 1 | 1 |

The defaults are the values extracted from the most recent successful
Predict run, so the simulator always starts from a real page.

### 8.2 Outputs

A card per model shows the new probability and a **`Δ pts vs original`**
delta. In the screenshot all sliders sit at their original values, so
every delta reads `Δ +0.0 pts vs original`. Move any slider — the
probabilities and deltas update instantly without a re-scrape.

### 8.3 Workflow

A typical workflow:

1. Run a real prediction in the **Predict** tab.
2. Switch to **Recommendations** to see what the model thinks would
   help.
3. Switch to **What-if** and apply the suggested change (e.g. set the
   meta description slider from 0 to 150). Watch the per-model
   probabilities move.
4. Iterate on the actual page and re-run Predict to confirm.

---

## 9. About tab

A static tab summarising the project's objective, data scope,
methodology, NETS 1500 course-topic coverage, and team work split.
Useful as a one-screen orientation for first-time viewers.

---

## 10. Optional — re-running the data pipeline

The committed corpus and trained models reproduce the dashboard
without any external API calls. If you want to re-run the pipeline
end-to-end (e.g. on fresh scrapes), use the Makefile:

```bash
make install        # pip install -r requirements.txt
make scrape         # crawl all dev-doc domains (~25 min, 1 req/s)
make queries        # derive topic queries from <title> tags
make serp           # fetch top-10 SERP via Brave Search (~25 min)
make features       # build data/processed/features.csv
make graph          # build link graph + merge graph features
make train          # train all 4 models (LR + RF + XGBoost + MLP)
make dashboard      # launch the Streamlit dashboard
```

Or, the cheapest end-to-end path (skip three of the four models, train
only XGBoost):

```bash
make train-fast
make dashboard
```

The full pipeline is also runnable as eight individual CLI commands
(`python -m src.scraping.doc_scraper`, etc.). See the comments in
`Makefile` for the per-step commands.

---

## 11. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `streamlit: command not found` | The virtualenv isn't active. Run `source .venv/bin/activate` (your prompt should show `(.venv)`). |
| Dashboard launches but tabs are empty | `data/processed/features.csv` is missing. Run `make features` (requires the scrape + SERP steps to have completed). |
| Predict tab returns "fetch failed" | The target URL is unreachable, blocks crawlers, or returned a non-200. Try a different page. |
| SHAP panel doesn't appear | The XGBoost joblib (`models/xgboost.joblib`) is missing. Run `python -m src.models.boosting` to regenerate. |
| Live prediction looks suspiciously low | The page isn't in the training link graph; the dashboard median-fills graph features so the live page isn't penalised on signals it can't supply. If the score still looks off, inspect the SHAP panel to see which features are driving it. |
| Topic query is misleading (page `<title>` is just a version number) | Use the **Topic query (override)** box on the Predict tab and click **Apply query** to re-featurise without rescraping. |

---

## 12. File map (where to look in the source)

| What | Where |
|------|-------|
| Dashboard entrypoint | `src/dashboard/app.py` |
| Live URL scoring + median-fill logic | `src/dashboard/app.py` (Predict tab handler) |
| Custom CSS / theming | `src/dashboard/styles.py` |
| Scraper (async, robots.txt-aware) | `src/scraping/doc_scraper.py` |
| SERP client (Brave / SerpApi) | `src/scraping/serp_client.py` |
| Feature pipeline | `src/features/{content,metadata,structural,build_features}.py` |
| Class-imbalance handling | `src/features/balance.py` + `scripts/balance_dataset.py` |
| Link graph + centrality features | `src/graph/{build_graph,graph_features}.py` |
| Models + evaluation harness | `src/models/{baseline,tree_models,boosting,neural,evaluate}.py` |
| Recommendation engine (rules + SHAP) | `src/recommendations/recommend.py` |
| Pipeline orchestrator | `Makefile` |
| Trained artefacts | `models/{baseline,random_forest,xgboost}.joblib`, `models/mlp_checkpoint.pt`, `models/metrics/*.json` |
| Final feature matrix | `data/processed/features.csv` |
