"""
Rigorous Evaluation for Semantic Recipe Recommendation System - REVISED

Changes versus the previous version (each one answers a reviewer comment):
 1. Random baseline is seeded, samples WITHOUT replacement, and is averaged over
    N_RANDOM_RUNS (default 1000) draws per query -> reproducible mean and SD
    (comments 0, 18, 21, 29).
 2. Diversity (category entropy) is reported for TF-IDF and random too (comment 19).
 3. Top-10 titles, categories and a per-item "relevant" flag are saved for the
    semantic and TF-IDF models, plus a rank-1 check (comment 22).
 4. Per-query MAP@10 / NDCG@10 table + CSV (comment 28).
 5. Paired Wilcoxon signed-rank test, semantic vs TF-IDF / random (comment 23;
    exploratory only - 8 hand-written queries are not a random sample).
 6. Expected random Precision@10 = ground-truth fraction per query (comment 29).
 7. 'overall_quality_incl_zero' added next to the original 'overall_quality',
    which averages only metrics > 0.
 8. Figures 3-5 regenerated + new Figure 6 (per-query MAP/NDCG).
    Figures can be rebuilt from a saved JSON without re-running anything:
        python evaluation.py --figures-only evaluation_results/rigorous_evaluation.json

Usage:
    python evaluation.py                      # full evaluation
    python evaluation.py --figures-only FILE  # only redraw figures from JSON
"""
# evaluation.py
import argparse
import json
import os
import textwrap
import warnings
from datetime import datetime
from typing import List, Set

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    OUTPUT_DIR = "./evaluation_results"
    TOP_K = 10
    RANDOM_SEED = 42
    N_RANDOM_RUNS = 1000
    SHOW_RANDOM_ERROR_BARS = False   # True = draw +/-1 SD bars on the random baseline in Fig. 3 and 4

    # Semantic Test Queries - queries that require understanding, not keywords
    SEMANTIC_QUERIES = {
        # Query requires understanding "comfort" concept
        "hearty casserole for dinner": {
            "expected_categories": ["Casserole", "One Dish Meal", "Main Dish", "Meat and Poultry"],
            "expected_keywords": ["Casserole", "Baked", "Hearty", "Comfort", "Easy"],
            "avoid_keywords": ["Salad", "Raw", "Cold"]
        },

        # Query requires understanding nutrition and timing
        "protein-packed post-workout meal": {
            "min_protein": 15,  # grams (lowered for more matches)
            "expected_ingredients": ["chicken", "beef", "fish", "egg", "protein", "turkey"],
            "expected_keywords": ["Protein", "High-Protein", "Meat"]
        },

        # Query requires understanding convenience
        "quick meal with pantry staples": {
            "max_time_minutes": 45,  # More flexible
            "expected_keywords": ["Easy", "Quick", "Simple", "15-Minute", "30-Minute"],
            "expected_ingredients": ["pasta", "rice", "bean", "tomato"]
        },

        # Query requires understanding concept without exact keywords
        "healthy weeknight dinner for busy parents": {
            "max_time_minutes": 60,
            "expected_keywords": ["Easy", "Quick", "Healthy", "Weeknight", "Simple", "One-Pot"],
            "expected_categories": ["Main Dish", "One Dish Meal", "Meat and Poultry"]
        },

        # Query requires understanding specific dietary need
        "filling vegetarian meal high in iron": {
            "expected_ingredients": ["spinach", "lentil", "bean", "tofu", "quinoa", "kale"],
            "avoid_ingredients": ["chicken", "beef", "pork", "fish", "meat"],
            "expected_keywords": ["Vegetarian", "Vegan", "Plant-Based"]
        },

        # Query requires understanding flavor profile
        "spicy asian-inspired dish": {
            "expected_ingredients": ["chili", "ginger", "soy", "sesame", "garlic", "sriracha"],
            "expected_keywords": ["Asian", "Chinese", "Thai", "Korean", "Spicy", "Hot"],
            "expected_categories": ["Asian", "World Cuisine"]
        },

        # Query requires understanding occasion
        "special occasion roasted meat": {
            "expected_keywords": ["Roast", "Baked", "Oven", "Holiday", "Special"],
            "expected_categories": ["Meat and Poultry", "Main Dish", "Roast"],
            "expected_ingredients": ["beef", "chicken", "pork", "lamb", "turkey"]
        },

        # Query requires understanding texture/consistency
        "crispy baked finger foods": {
            "expected_keywords": ["Crispy", "Baked", "Crunchy", "Fried", "Breaded"],
            "expected_categories": ["Appetizers", "Snacks", "Finger Food"],
            "avoid_keywords": ["Soft", "Creamy", "Smooth", "Sauce"]
        }
    }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def parse_time_to_minutes(time_value) -> float:
    """
    Parse time values (string or numeric) to minutes
    Handles formats like: "PT30M", "30", 30, "1H", etc.
    """
    if pd.isna(time_value):
        return 0.0

    # Already numeric
    if isinstance(time_value, (int, float)):
        return float(time_value)

    # String parsing
    time_str = str(time_value).upper().strip()

    if not time_str or time_str == '0':
        return 0.0

    # ISO 8601 duration format: PT30M, PT1H30M, etc.
    if time_str.startswith('PT'):
        minutes = 0.0
        time_str = time_str[2:]  # Remove 'PT'

        # Extract hours
        if 'H' in time_str:
            hours_part = time_str.split('H')[0]
            try:
                minutes += float(hours_part) * 60
            except ValueError:
                pass
            time_str = time_str.split('H')[1] if 'H' in time_str else time_str

        # Extract minutes
        if 'M' in time_str:
            mins_part = time_str.split('M')[0]
            try:
                minutes += float(mins_part)
            except ValueError:
                pass

        return minutes

    # Try direct numeric conversion
    try:
        return float(time_str)
    except ValueError:
        return 0.0


def get_total_time(row) -> float:
    """Get total time (cook + prep) in minutes"""
    cook_time = parse_time_to_minutes(row.get('CookTime', 0))
    prep_time = parse_time_to_minutes(row.get('PrepTime', 0))
    return cook_time + prep_time


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def precision_at_k(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Precision@K"""
    if k == 0:
        return 0.0
    return len(set(recommended_ids[:k]) & relevant_ids) / k


def recall_at_k(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Recall@K"""
    if len(relevant_ids) == 0:
        return 0.0
    return len(set(recommended_ids[:k]) & relevant_ids) / len(relevant_ids)


def average_precision(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Average Precision@K"""
    if len(relevant_ids) == 0:
        return 0.0

    score = 0.0
    num_hits = 0.0

    for i, rec_id in enumerate(recommended_ids[:k]):
        if rec_id in relevant_ids:
            num_hits += 1.0
            score += num_hits / (i + 1.0)

    return score / min(len(relevant_ids), k)


def reciprocal_rank(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Reciprocal Rank@K"""
    for rank, rec_id in enumerate(recommended_ids[:k], start=1):
        if rec_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain@K (binary relevance)"""
    dcg = 0.0
    for i, rec_id in enumerate(recommended_ids[:k]):
        if rec_id in relevant_ids:
            dcg += 1.0 / np.log2(i + 2)

    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_ids), k)))

    return dcg / idcg if idcg > 0 else 0.0


def entropy_diversity(categories) -> float:
    """
    Normalised Shannon entropy of the category distribution in a result list.
        H = -sum p_i * log2(p_i);   diversity = H / log2(N)
    N = number of results (10), so 1.0 means all results are in different categories.
    Each recipe has ONE RecipeCategory.
    """
    cats = pd.Series(list(categories))
    n = len(cats)
    if n == 0:
        return 0.0
    proportions = cats.value_counts() / n
    entropy = -sum(p * np.log2(p) for p in proportions if p > 0)
    max_entropy = np.log2(n)
    return entropy / max_entropy if max_entropy > 0 else 0.0


def diversity_score(recommendations: pd.DataFrame) -> float:
    """Measure diversity by category distribution"""
    if 'RecipeCategory' not in recommendations.columns:
        return 0.0
    return entropy_diversity(recommendations['RecipeCategory'].tolist())


def compute_metrics(rec_ids, relevant_ids, k):
    return (precision_at_k(rec_ids, relevant_ids, k),
            recall_at_k(rec_ids, relevant_ids, k),
            average_precision(rec_ids, relevant_ids, k),
            reciprocal_rank(rec_ids, relevant_ids, k),
            ndcg_at_k(rec_ids, relevant_ids, k))


# ============================================================================
# BASELINE MODELS
# ============================================================================

class TFIDFBaseline:
    """TF-IDF baseline for comparison (same recipe_text and candidate set as the semantic model)"""

    def __init__(self):
        self.vectorizer = None
        self.recipe_vectors = None
        self.recipes_df = None

    def fit(self, recipes_df: pd.DataFrame):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.recipes_df = recipes_df

        print("\nFitting TF-IDF baseline...")
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )

        recipe_texts = recipes_df['recipe_text'].fillna('').tolist()
        self.recipe_vectors = self.vectorizer.fit_transform(recipe_texts)
        print(f"  ✓ TF-IDF fitted: {self.recipe_vectors.shape}")

    def recommend(self, query: str, top_k: int = 10) -> pd.DataFrame:
        """Get recommendations using TF-IDF"""
        from sklearn.metrics.pairwise import cosine_similarity
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.recipe_vectors).flatten()

        top_indices = np.argsort(similarities)[-top_k:][::-1]
        top_similarities = similarities[top_indices]

        results = self.recipes_df.iloc[top_indices].copy()
        results['similarity_score'] = top_similarities
        results['rank'] = range(1, len(results) + 1)

        return results


class RandomBaseline:
    """
    Random baseline: seeded, sampled WITHOUT replacement within a result list,
    and averaged over many independent draws (repeated_metrics).
    """

    def __init__(self, seed: int = Config.RANDOM_SEED):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.recipes_df = None

    def fit(self, recipes_df: pd.DataFrame):
        self.recipes_df = recipes_df
        self.ids = recipes_df['RecipeId'].to_numpy()
        self.cats = (recipes_df['RecipeCategory'].to_numpy()
                     if 'RecipeCategory' in recipes_df.columns else None)
        self.n = len(self.ids)
        print(f"\n✓ Random baseline ready (seed={self.seed})")

    def recommend(self, query: str, top_k: int = 10) -> pd.DataFrame:
        """One random draw (illustration only; metrics use repeated_metrics)"""
        idx = self.rng.choice(self.n, size=top_k, replace=False)
        results = self.recipes_df.iloc[idx].copy()
        results['similarity_score'] = self.rng.random(top_k)
        results['rank'] = range(1, len(results) + 1)
        return results

    def repeated_metrics(self, relevant_ids: Set[int], k: int = 10, n_runs: int = 1000) -> np.ndarray:
        """
        n_runs independent random draws.
        Returns array (n_runs, 6): precision, recall, MAP, MRR, NDCG, diversity
        """
        out = np.empty((n_runs, 6))
        for i in range(n_runs):
            idx = self.rng.choice(self.n, size=k, replace=False)
            rec = self.ids[idx].tolist()
            out[i, :5] = compute_metrics(rec, relevant_ids, k)
            out[i, 5] = entropy_diversity(self.cats[idx]) if self.cats is not None else 0.0
        return out


# ============================================================================
# SEMANTIC QUALITY CHECKS
# ============================================================================

def check_semantic_quality(recommendations: pd.DataFrame, query_criteria: dict) -> dict:
    """Check if recommendations meet semantic criteria"""
    metrics = {}

    # Check expected categories
    if 'expected_categories' in query_criteria:
        expected = query_criteria['expected_categories']
        matches = recommendations['RecipeCategory'].apply(
            lambda x: any(cat.lower() in str(x).lower() for cat in expected)
        ).sum()
        metrics['category_match'] = matches / len(recommendations)

    # Check expected keywords
    if 'expected_keywords' in query_criteria:
        expected = query_criteria['expected_keywords']
        matches = recommendations['Keywords'].apply(
            lambda x: any(kw.lower() in str(x).lower() for kw in expected)
        ).sum()
        metrics['keyword_match'] = matches / len(recommendations)

    # Check avoid keywords
    if 'avoid_keywords' in query_criteria:
        avoid = query_criteria['avoid_keywords']
        avoids = recommendations['Keywords'].apply(
            lambda x: not any(kw.lower() in str(x).lower() for kw in avoid)
        ).sum()
        metrics['keyword_avoid'] = avoids / len(recommendations)

    # Check expected ingredients
    if 'expected_ingredients' in query_criteria:
        expected = query_criteria['expected_ingredients']
        matches = recommendations['RecipeIngredientParts'].apply(
            lambda x: any(ing.lower() in str(x).lower() for ing in expected)
        ).sum()
        metrics['ingredient_match'] = matches / len(recommendations)

    # Check avoid ingredients
    if 'avoid_ingredients' in query_criteria:
        avoid = query_criteria['avoid_ingredients']
        avoids = recommendations['RecipeIngredientParts'].apply(
            lambda x: not any(ing.lower() in str(x).lower() for ing in avoid)
        ).sum()
        metrics['ingredient_avoid'] = avoids / len(recommendations)

    # Check time constraints
    if 'max_time_minutes' in query_criteria:
        max_time = query_criteria['max_time_minutes']
        total_times = recommendations.apply(get_total_time, axis=1)
        within_time = (total_times <= max_time).sum()
        metrics['time_constraint'] = within_time / len(recommendations)

    # Check nutrition constraints
    if 'min_protein' in query_criteria:
        min_protein = query_criteria['min_protein']
        meets_protein = (recommendations['ProteinContent'].fillna(0) >= min_protein).sum()
        metrics['nutrition_constraint'] = meets_protein / len(recommendations)

    # Overall quality
    all_values = list(metrics.values())
    applicable_metrics = [v for v in all_values if v > 0]
    # ORIGINAL definition: averages only metrics > 0 (zeros are dropped -> inflates the score)
    metrics['overall_quality'] = np.mean(applicable_metrics) if applicable_metrics else 0.0
    # NEW: plain mean over every applicable check, zeros included
    metrics['overall_quality_incl_zero'] = np.mean(all_values) if all_values else 0.0

    return metrics


# ============================================================================
# FLEXIBLE GROUND TRUTH
# ============================================================================

def generate_flexible_ground_truth(recipes_df: pd.DataFrame, query_criteria: dict) -> Set[int]:
    """
    Generate ground truth with flexible criteria
    At least ONE positive criterion must match, and NO negative criteria should match
    """
    positive_mask = pd.Series(False, index=recipes_df.index)
    negative_mask = pd.Series(False, index=recipes_df.index)

    # POSITIVE CRITERIA (need at least one)

    if 'expected_categories' in query_criteria:
        expected = query_criteria['expected_categories']
        cat_match = recipes_df['RecipeCategory'].apply(
            lambda x: any(cat.lower() in str(x).lower() for cat in expected)
        )
        positive_mask |= cat_match

    if 'expected_keywords' in query_criteria:
        expected = query_criteria['expected_keywords']
        kw_match = recipes_df['Keywords'].apply(
            lambda x: any(kw.lower() in str(x).lower() for kw in expected)
        )
        positive_mask |= kw_match

    if 'expected_ingredients' in query_criteria:
        expected = query_criteria['expected_ingredients']
        ing_match = recipes_df['RecipeIngredientParts'].apply(
            lambda x: any(ing.lower() in str(x).lower() for ing in expected)
        )
        positive_mask |= ing_match

    # NEGATIVE CRITERIA (must avoid all)

    if 'avoid_keywords' in query_criteria:
        avoid = query_criteria['avoid_keywords']
        has_avoid = recipes_df['Keywords'].apply(
            lambda x: any(kw.lower() in str(x).lower() for kw in avoid)
        )
        negative_mask |= has_avoid

    if 'avoid_ingredients' in query_criteria:
        avoid = query_criteria['avoid_ingredients']
        has_avoid = recipes_df['RecipeIngredientParts'].apply(
            lambda x: any(ing.lower() in str(x).lower() for ing in avoid)
        )
        negative_mask |= has_avoid

    # CONSTRAINTS (hard filters)
    constraint_mask = pd.Series(True, index=recipes_df.index)

    if 'max_time_minutes' in query_criteria:
        max_time = query_criteria['max_time_minutes']
        total_times = recipes_df.apply(get_total_time, axis=1)
        constraint_mask &= (total_times <= max_time) | (total_times == 0)  # Allow missing times

    if 'min_protein' in query_criteria:
        min_protein = query_criteria['min_protein']
        constraint_mask &= (recipes_df['ProteinContent'].fillna(0) >= min_protein)

    # FINAL: At least one positive, no negatives, meets constraints
    final_mask = positive_mask & ~negative_mask & constraint_mask

    relevant_recipes = recipes_df[final_mask]
    return set(relevant_recipes['RecipeId'].tolist())


# ============================================================================
# COMPARATIVE EVALUATION
# ============================================================================

def top10_records(recs: pd.DataFrame, relevant_ids: Set[int]) -> list:
    """Per-item evidence for the manuscript: rank, title, category, relevant?"""
    rows = []
    for rank, (_, r) in enumerate(recs.iterrows(), start=1):
        rows.append({
            'rank': rank,
            'recipe_id': int(r['RecipeId']),
            'name': str(r['Name']),
            'category': str(r.get('RecipeCategory', '')),
            'relevant': bool(r['RecipeId'] in relevant_ids),
        })
    return rows


def wilcoxon_test(a, b):
    """Paired Wilcoxon signed-rank test (exploratory; n = number of queries)."""
    try:
        from scipy.stats import wilcoxon
        diffs = np.array(a) - np.array(b)
        if np.all(diffs == 0):
            return None
        stat, p = wilcoxon(a, b)
        return {'statistic': float(stat), 'p_value': float(p),
                'n_pairs': int(len(a)), 'n_nonzero': int(np.sum(diffs != 0)),
                'wins': int(np.sum(diffs > 0)), 'ties': int(np.sum(diffs == 0)),
                'losses': int(np.sum(diffs < 0))}
    except Exception as e:  # scipy missing, etc.
        return {'error': str(e)}


def evaluate_all_models(semantic_model, tfidf_model: TFIDFBaseline,
                        random_model: RandomBaseline, recipes_df: pd.DataFrame) -> dict:
    """Evaluate semantic model against baselines"""
    K = Config.TOP_K
    results = {
        'evaluation_date': datetime.now().isoformat(),
        'top_k': K,
        'total_recipes': len(recipes_df),
        'random_seed': Config.RANDOM_SEED,
        'random_runs': Config.N_RANDOM_RUNS,
        'queries': {},
        'model_comparison': {
            'semantic': {'precision': [], 'recall': [], 'map': [], 'mrr': [], 'ndcg': []},
            'tfidf': {'precision': [], 'recall': [], 'map': [], 'mrr': [], 'ndcg': []},
            'random': {'precision': [], 'recall': [], 'map': [], 'mrr': [], 'ndcg': []}
        }
    }
    random_precision_runs = []   # one (n_runs,) vector per query -> macro mean/SD of random
    expected_random_p = []

    print("\n" + "=" * 70)
    print("SEMANTIC EVALUATION - COMPARING MODELS")
    print("=" * 70)

    for query, criteria in Config.SEMANTIC_QUERIES.items():
        print(f"\n{'=' * 70}")
        print(f"Query: '{query}'")
        print('=' * 70)

        relevant_ids = generate_flexible_ground_truth(recipes_df, criteria)

        if len(relevant_ids) == 0:
            print("⚠ No ground truth found, skipping query")
            continue

        gt_fraction = len(relevant_ids) / len(recipes_df)
        print(f"\nGround truth: {len(relevant_ids)} relevant recipes ({gt_fraction * 100:.2f}% of dataset)")
        print(f"Expected random Precision@{K} = ground-truth fraction = {gt_fraction:.4f}")

        try:
            semantic_recs, _ = semantic_model.recommend(query, top_k=K, return_full_recipes=True,
                                                        show_timing=False)
            tfidf_recs = tfidf_model.recommend(query, top_k=K)
        except Exception as e:
            print(f"⚠ Error getting recommendations: {e}")
            continue

        semantic_ids = semantic_recs['RecipeId'].tolist()
        tfidf_ids = tfidf_recs['RecipeId'].tolist()

        # Random: n_runs independent draws -> mean and SD
        rand_runs = random_model.repeated_metrics(relevant_ids, K, Config.N_RANDOM_RUNS)
        rand_mean = rand_runs.mean(axis=0)
        rand_sd = rand_runs.std(axis=0)
        random_precision_runs.append(rand_runs[:, 0])
        expected_random_p.append(gt_fraction)

        per_model = {
            'semantic': compute_metrics(semantic_ids, relevant_ids, K),
            'tfidf': compute_metrics(tfidf_ids, relevant_ids, K),
            'random': tuple(rand_mean[:5]),
        }

        query_results = {'ground_truth_size': len(relevant_ids),
                         'ground_truth_fraction': round(gt_fraction, 5),
                         'expected_random_precision': round(gt_fraction, 4),
                         'models': {}}

        for model_name, (p, r, ap, rr, ndcg) in per_model.items():
            query_results['models'][model_name] = {
                f'Precision@{K}': round(float(p), 3),
                f'Recall@{K}': round(float(r), 5),
                f'MAP@{K}': round(float(ap), 4),
                f'MRR@{K}': round(float(rr), 4),
                f'NDCG@{K}': round(float(ndcg), 4)
            }
            for key, val in zip(['precision', 'recall', 'map', 'mrr', 'ndcg'], (p, r, ap, rr, ndcg)):
                results['model_comparison'][model_name][key].append(float(val))

        query_results['random_sd'] = {
            f'Precision@{K}': round(float(rand_sd[0]), 4),
            f'MAP@{K}': round(float(rand_sd[2]), 4),
            f'MRR@{K}': round(float(rand_sd[3]), 4),
            f'NDCG@{K}': round(float(rand_sd[4]), 4),
        }

        # Semantic quality
        semantic_quality = check_semantic_quality(semantic_recs, criteria)
        query_results['semantic_quality'] = {k: round(float(v), 3) for k, v in semantic_quality.items()}

        # Diversity for all three methods
        semantic_div = diversity_score(semantic_recs)
        query_results['diversity'] = round(semantic_div, 3)          # kept for backwards compatibility
        query_results['diversity_tfidf'] = round(diversity_score(tfidf_recs), 3)
        query_results['diversity_random'] = round(float(rand_mean[5]), 3)

        # Evidence for the manuscript (rank-1 outputs etc.)
        query_results['top10'] = {
            'semantic': top10_records(semantic_recs, relevant_ids),
            'tfidf': top10_records(tfidf_recs, relevant_ids),
        }
        query_results['rank1_relevant'] = {
            'semantic': bool(semantic_ids[0] in relevant_ids),
            'tfidf': bool(tfidf_ids[0] in relevant_ids),
        }

        results['queries'][query] = query_results

        print(f"\n{'Model':<15} {'P@10':<8} {'R@10':<10} {'MAP@10':<8} {'MRR@10':<8} {'NDCG@10':<8}")
        print("-" * 70)
        for model_name in ['semantic', 'tfidf', 'random']:
            m = query_results['models'][model_name]
            print(f"{model_name:<15} "
                  f"{m[f'Precision@{K}']:<8.3f} "
                  f"{m[f'Recall@{K}']:<10.5f} "
                  f"{m[f'MAP@{K}']:<8.4f} "
                  f"{m[f'MRR@{K}']:<8.4f} "
                  f"{m[f'NDCG@{K}']:<8.4f}")
        print(f"(random = mean of {Config.N_RANDOM_RUNS} seeded draws, SD of P@10 = {rand_sd[0]:.3f})")
        print(f"\nSemantic Quality Score: {semantic_quality['overall_quality']:.3f} "
              f"(incl. zeros: {semantic_quality['overall_quality_incl_zero']:.3f})")
        print(f"Diversity  semantic {semantic_div:.3f} | tfidf {query_results['diversity_tfidf']:.3f} "
              f"| random {query_results['diversity_random']:.3f}")
        print(f"Rank-1 relevant?  semantic: {query_results['rank1_relevant']['semantic']}  "
              f"tfidf: {query_results['rank1_relevant']['tfidf']}")

    # ------------------------------------------------------------------
    # Macro averages
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("MACRO-AVERAGED RESULTS")
    print("=" * 70)

    for model_name in ['semantic', 'tfidf', 'random']:
        avg_metrics = {}
        for metric in ['precision', 'recall', 'map', 'mrr', 'ndcg']:
            scores = results['model_comparison'][model_name][metric]
            if scores:
                digits = 3 if metric == 'precision' else 5 if metric == 'recall' else 4
                avg_metrics[f'{metric.upper()}@{K}'] = round(float(np.mean(scores)), digits)
            else:
                avg_metrics[f'{metric.upper()}@{K}'] = 0.0

        results['model_comparison'][model_name]['macro_average'] = avg_metrics

        print(f"\n{model_name.upper()} Model:")
        for metric_name, value in avg_metrics.items():
            if 'RECALL' in metric_name:
                print(f"  {metric_name}: {value:.5f}")
            elif 'PRECISION' in metric_name:
                print(f"  {metric_name}: {value:.3f}")
            else:
                print(f"  {metric_name}: {value:.4f}")

    # Random macro Precision@10: distribution over runs + analytic expectation
    if random_precision_runs:
        macro_runs = np.mean(random_precision_runs, axis=0)       # one macro value per run
        results['random_macro_precision'] = {
            'mean': round(float(macro_runs.mean()), 4),
            'sd': round(float(macro_runs.std()), 4),
            'ci95': [round(float(np.percentile(macro_runs, 2.5)), 4),
                     round(float(np.percentile(macro_runs, 97.5)), 4)],
            'analytic_expectation': round(float(np.mean(expected_random_p)), 4),
        }
        r = results['random_macro_precision']
        print(f"\nRandom macro Precision@{K}: {r['mean']:.4f} ± {r['sd']:.4f} (SD over runs), "
              f"95% interval {r['ci95']}, analytic expectation {r['analytic_expectation']:.4f}")

    # Improvements
    sem_p = results['model_comparison']['semantic']['macro_average'][f'PRECISION@{K}']
    tf_p = results['model_comparison']['tfidf']['macro_average'][f'PRECISION@{K}']
    rd_p = results['model_comparison']['random']['macro_average'][f'PRECISION@{K}']
    results['improvement'] = {}
    if tf_p > 0:
        results['improvement']['semantic_vs_tfidf_pct'] = round((sem_p - tf_p) / tf_p * 100, 1)
    if rd_p > 0:
        results['improvement']['semantic_vs_random_pct'] = round((sem_p - rd_p) / rd_p * 100, 1)
    for k_, v_ in results['improvement'].items():
        print(f"{k_}: {v_:+.1f}% (Precision@{K})")

    # Exploratory paired tests (8 hand-written queries -> do NOT claim population-level significance)
    stats = {}
    mc = results['model_comparison']
    for metric in ['precision', 'map', 'ndcg']:
        for other in ['tfidf', 'random']:
            stats[f'semantic_vs_{other}_{metric}'] = wilcoxon_test(mc['semantic'][metric], mc[other][metric])
    results['wilcoxon_exploratory'] = stats
    print("\nExploratory paired Wilcoxon signed-rank tests (per-query values, n = #queries):")
    for name, s in stats.items():
        if s and 'p_value' in s:
            print(f"  {name}: p = {s['p_value']:.4f}  (wins {s['wins']}, ties {s['ties']}, losses {s['losses']})")

    return results


# ============================================================================
# TABLE PRINTING / CSV EXPORT
# ============================================================================

def print_formatted_tables(results: dict):
    K = results.get('top_k', 10)
    total_recipes = results['total_recipes']

    print("\n" + "=" * 95)
    print("Table 2. Precision@10 comparison across individual semantic queries")
    print("=" * 95)
    print(f"\n{'Query':<45} {'Ground Truth':<15} {'Semantic':<12} {'TF-IDF':<12} {'Random':<12}")
    print(f"{'':45} {'Size (%)':<15} {'P@10':<12} {'P@10':<12} {'P@10':<12}")
    print("-" * 95)

    for query, q in results['queries'].items():
        gt_pct = f"{(q['ground_truth_size'] / total_recipes) * 100:.2f}%"
        m = q['models']
        print(f"{query:<45} {gt_pct:>15} "
              f"{m['semantic'][f'Precision@{K}']:>12.3f} "
              f"{m['tfidf'][f'Precision@{K}']:>12.3f} "
              f"{m['random'][f'Precision@{K}']:>12.3f}")
    print("=" * 95)

    print("\n" + "=" * 95)
    print("Table 3. Semantic Quality and Diversity Scores")
    print("=" * 95)
    print(f"\n{'Semantic Query':<50} {'Semantic Quality':<20} {'Diversity':<12}")
    print(f"{'':50} {'Score':<20} {'Score':<12}")
    print("-" * 95)
    for query, q in results['queries'].items():
        print(f"{query:<50} {q['semantic_quality']['overall_quality']:>20.3f} {q['diversity']:>12.3f}")
    print("=" * 95)

    print("\n" + "=" * 95)
    print("Per-query MAP@10 and NDCG@10 (semantic vs TF-IDF)")
    print("=" * 95)
    print(f"\n{'Query':<45} {'MAP Sem':>9} {'MAP TF':>9} {'NDCG Sem':>10} {'NDCG TF':>9}")
    print("-" * 95)
    for query, q in results['queries'].items():
        m = q['models']
        print(f"{query:<45} {m['semantic'][f'MAP@{K}']:>9.4f} {m['tfidf'][f'MAP@{K}']:>9.4f} "
              f"{m['semantic'][f'NDCG@{K}']:>10.4f} {m['tfidf'][f'NDCG@{K}']:>9.4f}")
    print("=" * 95)


def export_csvs(results: dict, output_dir: str):
    """per_query_metrics.csv and top10_results.csv for the manuscript / reviewers."""
    K = results.get('top_k', 10)
    rows, top_rows = [], []
    for query, q in results['queries'].items():
        for model_name, m in q['models'].items():
            rows.append({'query': query, 'model': model_name,
                         'ground_truth_size': q['ground_truth_size'], **m})
        for model_name, items in q.get('top10', {}).items():
            for it in items:
                top_rows.append({'query': query, 'model': model_name, **it})
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, 'per_query_metrics.csv'), index=False)
    if top_rows:
        pd.DataFrame(top_rows).to_csv(os.path.join(output_dir, 'top10_results.csv'), index=False)
    print("\n✓ CSVs saved: per_query_metrics.csv, top10_results.csv")


# ============================================================================
# VISUALIZATION (RESULT FIGURES)
# ============================================================================

COLORS = {"semantic": "#1f77b4", "tfidf": "#ff7f0e", "random": "#2ca02c"}


def _label(q: str, width: int = 16) -> str:
    t = (q[0].upper() + q[1:]).replace("asian", "Asian")
    return textwrap.fill(t, width, break_on_hyphens=False, break_long_words=False)


def _bar_labels(ax, bars, fmt="{:.2f}", size=7):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size)


def generate_figures(results: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    K = results.get("top_k", 10)
    n_runs = results.get("random_runs")
    rand_label = f"Random (mean of {n_runs:,} runs)" if n_runs else "Random"
    queries = list(results["queries"].keys())
    qs = results["queries"]

    # ---------------- Figure 3: macro-averaged performance ----------------
    macro = results["model_comparison"]
    metrics = [f"PRECISION@{K}", f"MAP@{K}", f"MRR@{K}", f"NDCG@{K}"]
    names = ["semantic", "tfidf", "random"]
    labels = {"semantic": "Semantic", "tfidf": "TF-IDF", "random": rand_label}
    x = np.arange(len(metrics))
    w = 0.26

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, m in enumerate(names):
        vals = [macro[m]["macro_average"][k] for k in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=labels[m], color=COLORS[m],
                      edgecolor="black", linewidth=0.5)
        _bar_labels(ax, bars, "{:.3f}")
    rm = results.get("random_macro_precision")
    if rm and Config.SHOW_RANDOM_ERROR_BARS:
        ax.errorbar(x[0] + w, rm["mean"], yerr=rm["sd"], fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("PRECISION", "Precision") for m in metrics])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title(f"Macro-Averaged Retrieval Performance (Top-{K}, 8 queries)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "figure_3_macro_performance.png"), dpi=300)
    plt.close(fig)

    # ---------------- Figure 4: query-wise Precision@10 ----------------
    x = np.arange(len(queries))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, m in enumerate(names):
        vals = [qs[q]["models"][m][f"Precision@{K}"] for q in queries]
        yerr = None
        if m == "random" and Config.SHOW_RANDOM_ERROR_BARS and all("random_sd" in qs[q] for q in queries):
            yerr = [qs[q]["random_sd"][f"Precision@{K}"] for q in queries]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=labels[m], color=COLORS[m],
                      edgecolor="black", linewidth=0.5,
                      yerr=yerr, capsize=2, error_kw={"lw": 0.8})
        _bar_labels(ax, bars, "{:.3f}", size=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([_label(q) for q in queries], fontsize=8)
    ax.set_ylabel(f"Precision@{K}")
    ax.set_ylim(0, 1.15)
    ax.set_title("Query-wise Precision@10 Across Models")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "figure_4_query_precision.png"), dpi=300)
    plt.close(fig)

    # ---------------- Figure 5: quality and diversity per query (grouped bars) ----------------
    quality = np.array([qs[q]["semantic_quality"]["overall_quality"] for q in queries])
    diversity = np.array([qs[q]["diversity"] for q in queries])
    c_q, c_d = "#1f6aa5", "#e8832a"

    x = np.arange(len(queries))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - w / 2, quality, w, color=c_q, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, diversity, w, color=c_d, edgecolor="black", linewidth=0.6)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012,
                    f"{r.get_height():.3f}", ha="center", va="bottom",
                    fontsize=7, fontweight="bold")
    ax.axhline(quality.mean(), ls="--", lw=1, color=c_q)
    ax.axhline(diversity.mean(), ls="--", lw=1, color=c_d)
    ax.text(1.005, quality.mean() + 0.008, f"Mean: {quality.mean():.3f}", transform=ax.get_yaxis_transform(),
            color=c_q, fontsize=7, fontweight="bold", va="bottom", ha="left")
    ax.text(1.005, diversity.mean() - 0.008, f"Mean: {diversity.mean():.3f}", transform=ax.get_yaxis_transform(),
            color=c_d, fontsize=7, fontweight="bold", va="top", ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([_label(q, 18) for q in queries], fontsize=7, fontweight="bold")
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title("Semantic Quality Score and Diversity Score per Query", fontweight="bold", fontsize=10)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], ls="--", color=c_q, label="Semantic Quality Score"),
                       Line2D([0], [0], ls="--", color=c_d, label="Diversity Score")],
              loc="upper right", fontsize=7, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.subplots_adjust(right=0.9)
    fig.savefig(os.path.join(output_dir, "figure_5_quality_vs_diversity.png"), dpi=300)
    plt.close(fig)

    # ---------------- Figure 6 (new): per-query MAP and NDCG ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    x = np.arange(len(queries))
    w = 0.38
    for ax, metric in zip(axes, [f"MAP@{K}", f"NDCG@{K}"]):
        for i, m in enumerate(["semantic", "tfidf"]):
            vals = [qs[q]["models"][m][metric] for q in queries]
            bars = ax.bar(x + (i - 0.5) * w, vals, w, label=labels[m], color=COLORS[m],
                          edgecolor="black", linewidth=0.5)
            _bar_labels(ax, bars, "{:.3f}", size=6, )
        ax.set_xticks(x)
        ax.set_xticklabels([_label(q, 14) for q in queries], fontsize=7)
        ax.set_title(f"{metric} per query")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Per-Query MAP@10 and NDCG@10 (Semantic vs TF-IDF)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "figure_6_per_query_map_ndcg.png"), dpi=300)
    plt.close(fig)

    print("\n✓ Figures saved in", output_dir)
    print("  - figure_3_macro_performance.png")
    print("  - figure_4_query_precision.png")
    print("  - figure_5_quality_vs_diversity.png")
    print("  - figure_6_per_query_map_ndcg.png")


# ============================================================================
# MAIN
# ============================================================================

def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures-only", metavar="JSON",
                        help="redraw the figures from a saved rigorous_evaluation.json and exit")
    parser.add_argument("--output-dir", default=Config.OUTPUT_DIR)
    args = parser.parse_args()

    if args.figures_only:
        with open(args.figures_only) as f:
            results = json.load(f)
        generate_figures(results, args.output_dir)
        return

    from recommendation_system import RecipeRecommender   # imported here so --figures-only needs no model

    print("=" * 70)
    print("RIGOROUS SEMANTIC RECIPE RECOMMENDATION EVALUATION")
    print("=" * 70)

    print("\nLoading semantic recommendation model...")
    semantic_model = RecipeRecommender()
    semantic_model.load()
    recipes_df = semantic_model.recipes_df

    print("\nInitializing baseline models...")
    tfidf_model = TFIDFBaseline()
    tfidf_model.fit(recipes_df)

    random_model = RandomBaseline(seed=Config.RANDOM_SEED)
    random_model.fit(recipes_df)

    results = evaluate_all_models(semantic_model, tfidf_model, random_model, recipes_df)

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "rigorous_evaluation.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=_json_default)
    print(f"\n{'=' * 70}\n✓ Results saved to: {output_path}\n{'=' * 70}")

    print_formatted_tables(results)
    export_csvs(results, args.output_dir)
    generate_figures(results, args.output_dir)


if __name__ == "__main__":
    main()