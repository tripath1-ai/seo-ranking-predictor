SEO Ranking Predictor & Recommendation System
==============================================

NETS 1500 - Homework 5 Project
Rahil Patel (rahilp07@seas.upenn.edu)
Ayush Tripathi (tripath1@seas.upenn.edu)


Project description
-------------------

This project predicts whether a developer-documentation page (from sites
like docs.python.org, developer.mozilla.org, react.dev, nodejs.org,
kubernetes.io, and fastapi.tiangolo.com) will appear in Google's top-10
organic SERP results for the topic query derived from its own <title> tag.
We crawl ~1,300 pages across six domains, build a page-to-page link graph,
extract content, metadata, structural, TF-IDF, and graph-centrality
features, and label each page by joining against live SERP results from
the Brave Search API. A four-model classification sweep (Logistic
Regression, Random Forest, XGBoost, PyTorch MLP) is trained on the joined
feature matrix; Random Forest wins at F1 = 0.902 / ROC-AUC = 0.956 on a
stratified 80/20 hold-out. A seven-tab Streamlit dashboard exposes live
URL prediction, EDA, the link graph, model comparisons, and a SHAP-driven
recommendation engine that suggests concrete page edits ranked by
predicted impact. The implementation project deliverables are this readme
plus USER_MANUAL.md, which contains screenshots and a step-by-step run
guide.


Course-topic categories used (NETS 1500)
----------------------------------------

This is an implementation project that combines four of the listed
categories:

1. Information Networks (World Wide Web) - the entire pipeline operates
   on the open web: an async, robots.txt-aware crawler, a SERP labeling
   step against Google through the Brave Search API, and live URL
   scoring in the dashboard.

2. Document Search / Information Retrieval - corpus-fitted TF-IDF (1-2
   grams, top 50 terms) projects each page into a topical fingerprint;
   the binary target ("does this page rank in the top 10 for its own
   query?") is fundamentally a retrieval task, and the recommendation
   engine reasons about retrieval-relevant signals (title match, keyword
   density, meta description).

3. Graph and graph algorithms - page-to-page outbound links form a
   networkx.DiGraph. Each node receives pagerank (Page-Brin alpha = 0.85),
   hits_hub, hits_authority (Kleinberg), in_degree, out_degree, and local
   clustering coefficient. These graph features are first-class inputs
   to every model, and the dashboard's Graph tab visualizes them
   interactively.

4. Advanced topic - Recommendations - the recommendation engine combines
   hard-coded SEO best-practice rules (title length, H2 count, alt-text
   coverage, etc.) with per-prediction SHAP attributions from the trained
   tree models, so the top suggestion is the one with the largest
   predicted lift on that specific page rather than a generic checklist
   ordering.


Implementation deliverables
---------------------------

- Code - full pipeline under src/ (scraping, feature engineering, graph
  layer, models, recommendations, dashboard) plus runnable CLIs.

- User manual with screenshots - USER_MANUAL.md describes how to install
  dependencies, run each pipeline stage, launch the Streamlit dashboard,
  and use every tab (Predict, EDA, Graph, Models, Recommendations,
  What-if, About).

- Quick start:

      pip install -r requirements.txt
      streamlit run src/dashboard/app.py

  The committed corpus (data/processed/features.csv), trained models
  (models/{baseline,random_forest,xgboost}.joblib, mlp_checkpoint.pt),
  and saved metrics let a fresh clone reproduce the dashboard with no
  external API calls.


Work breakdown
--------------

Rahil Patel:
  Project scaffolding, async robots-aware document scraper, SERP client,
  graph layer (build_graph.py, graph_features.py), four-model training
  sweep (LR / RF / XGBoost / PyTorch MLP), recommendation engine, initial
  Streamlit dashboard, slide deck and speaker script.

Ayush Tripathi:
  Feature engineering pipeline (content / metadata / structural / TF-IDF),
  real-run training artefacts (final LR/RF/XGB/MLP joblibs and metrics
  JSONs), dashboard refinements (live-only Predict tab, SEO score,
  topic-query override, EDA scatter performance, URL persistence, visual
  polish), demo-fallback removal, README and USER_MANUAL.md authoring.


AI/LLM usage
------------

We used Anthropic's Claude as a coding assistant during development.
Concrete uses:

- Documentation drafting - initial drafts of README.md, USER_MANUAL.md,
  MODELING_DECISIONS.md, and data/README.md were generated from our notes
  and then edited by hand for accuracy.

- Boilerplate scaffolding - directory layout, requirements.txt skeleton,
  pytest configuration, and the per-module docstring/type-hint style.

- Recommendation rule skeleton - the initial list of SEO best-practice
  thresholds (title 30-60 chars, >= 2 H2s, alt-text >= 80%, etc.) was
  drafted by Claude from public SEO guidance and then reviewed and edited
  by us before the SHAP re-ranking layer was added on top.

- Light refactors and bugfix suggestions - used as a rubber-duck and
  occasional code reviewer; every accepted change was tested locally
  before committing.

All model code, feature-engineering logic, graph algorithms, evaluation
harness, dashboard interactions, and final prose were verified by us. No
AI was used at inference time inside the pipeline itself - the
recommendation engine is rules + SHAP, not an LLM.
