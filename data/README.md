# Dataset Inventory & Reproducibility — Codveda Data Science Suite

| Dataset File | Task(s) | Rows | License / Source | Notes |
|---|---|---:|---|---|
| `level_1_basic/data/iris.csv` | Cleaning, EDA, Classification, Clustering | 150 | Public UCI Iris benchmark | 3 balanced species classes |
| `level_1_basic/data/scraped_books_raw.csv` | Web Scraping | — | Offline HTML fixture + Books to Scrape sandbox | Offline fallback guarantees CI reproducibility |
| `level_2_intermediate/data/house_prices.csv` | Regression | 506 | Standard tabular housing benchmark | Space-delimited (`sep=r"\s+"`, `header=None`) |
| `level_2_intermediate/data/customer_churn.csv` | Classification / EDA | — | Public telecom churn benchmark | Tabular binary classification |
| `level_3_advanced/data/airline_passengers.csv` | Time Series (SARIMAX) | 144 | Classic monthly airline series | Strict chronological 120/24 split |
| `level_3_advanced/data/sentiment_reviews.csv` | Imbalanced NLP | 212 (8 classes >=15) | Public social-media sentiment benchmark | Filtered to classes with >=15 samples for 5-fold CV |

Run `python scripts/evaluate_all.py` to reproduce tracked metrics in `results/results_summary.json`.
