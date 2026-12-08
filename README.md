# Semantic Recipe Recommendation (Food.com)

Code and results for the paper on intent-driven recipe retrieval with sentence embeddings
(`all-mpnet-base-v2`), compared against TF-IDF and a random baseline.

The system needs no ratings or user history. Each recipe's text (name, category, keywords,
ingredients, instructions) is embedded once. A query is embedded the same way and recipes are
ranked by cosine similarity (a dot product, since the vectors are L2-normalized).

## Dataset

Food.com recipes and reviews (522,517 recipes, 1,401,982 reviews), downloaded from:
https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews (accessed 1.12.2026; licence: CC0: Public Domain).


The raw data is not included in this repository. Download it and place the files as described in
`preprocessing.py`.

## Environment

Python 3.11.9. Pinned versions are in `requirements.txt`.

```
pip install -r requirements.txt
```

Results in the paper were produced on an Intel Core i5-1135G7, 20 GB RAM, no GPU.

## Files

| File | Purpose |
|---|---|
| `preprocessing.py` | Cleans the raw data and builds `recipe_text`. Writes `processed_data/recipes_processed.parquet`. 34 of 522,517 records are removed (empty or dash-only names), leaving 522,483. |
| `embedding.py` | Encodes every `recipe_text` with `all-mpnet-base-v2` (768 dimensions, float32, batch size 32). About 33 hours on the CPU above. |
| `normalized.py` | Checks that the embedding norms are 1 (observed 0.9999998 to 1.0000001). |
| `recommendation_system.py` | Query encoding, dot-product similarity, full `np.argsort`, top-k retrieval, example queries and the latency benchmark. |
| `evaluation.py` | Eight-query evaluation: semantic vs TF-IDF vs random, metrics, exploratory Wilcoxon tests, figures and CSV/JSON export. |
| `token_count.py` | Token-length statistics for `recipe_text` against the 384-token limit. |

## Run order

```
python preprocessing.py
python embedding.py            # long run
python normalized.py
python recommendation_system.py
python token_count.py
python evaluation.py
```

Redraw the figures from a saved result file without recomputing:

```
python evaluation.py --figures-only evaluation_results/rigorous_evaluation.json
```

## Outputs (`evaluation_results/`)

- `rigorous_evaluation.json`: all aggregate and per-query metrics
- `per_query_metrics.csv`: per-query Precision@10, Recall@10, MAP@10, MRR@10, NDCG@10 and diversity
- `top10_results.csv`: top-10 titles and relevance flags for every query and method
- `token_length_stats.json`: token-length statistics
- `figure_3_macro_performance.png`, `figure_4_query_precision.png`,
  `figure_5_quality_vs_diversity.png`, `figure_6_per_query_map_ndcg.png`

## Evaluation protocol and limits

- Eight author-defined queries. Relevance labels are generated automatically from recipe metadata
  (keyword, category and ingredient matches, no negative terms, plus time and protein constraints).
  The constraints apply only to the labels. Retrieval applies no filters.
- Labels use fields that are also in the embedded text, so the evaluation is exploratory.
- The random baseline uses seed 42, 10 recipes without replacement per query, averaged over
  1,000 runs.
- TF-IDF: English stop words, unigrams and bigrams, 5,000 features, on the same `recipe_text`.
- Statistical tests are exploratory (8 queries, no multiple-comparison correction).
- 4.17% of recipes exceed the 384-token limit and are truncated.
- No user study was conducted.

## Model

`sentence-transformers/all-mpnet-base-v2`: https://huggingface.co/sentence-transformers/all-mpnet-base-v2
