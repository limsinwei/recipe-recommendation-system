"""
Semantic Recipe Recommendation System
Based on research methodology Section 3.4 - Intent-driven recommendation using cosine similarity
"""
# recommendation_system.py
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json
from typing import List, Dict, Tuple
import warnings
import time  # Added for timing
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration for recommendation system"""
    
    # Data paths
    RECIPES_PATH = "./processed_data/recipes_processed.parquet"
    EMBEDDINGS_PATH = "./embeddings/recipe_embeddings.npy"
    RECIPE_IDS_PATH = "./embeddings/recipe_ids.npy"
    METADATA_PATH = "./embeddings/embedding_metadata.json"
    
    # Model configuration
    MODEL_NAME = 'all-mpnet-base-v2'  # Must match embedding generation
    
    # Recommendation settings
    DEFAULT_TOP_K = 10


# ============================================================================
# RECIPE RECOMMENDER CLASS
# ============================================================================

class RecipeRecommender:
    """
    Semantic recipe recommendation system using pre-computed embeddings
    
    Note: First query after loading will be slower (~1000ms) due to model 
    initialization. Subsequent queries are much faster (~50-75ms). The load()
    method includes a warm-up query to eliminate this delay.
    """
    
    def __init__(self):
        """Initialize the recommender system"""
        self.model = None
        self.recipes_df = None
        self.recipe_embeddings = None
        self.recipe_ids = None
        self.recipe_id_to_idx = {}
        self.metadata = None
        
    def load(self):
        """Load all necessary data and models"""
        print("Loading Recipe Recommendation System...")
        print("="*60)
        
        # Load metadata
        print("\n1. Loading metadata...")
        with open(Config.METADATA_PATH, 'r') as f:
            self.metadata = json.load(f)
        print(f"   ✓ Model: {self.metadata['model_name']}")
        print(f"   ✓ Embedding dim: {self.metadata['embedding_dimension']}")
        print(f"   ✓ Recipes: {self.metadata['num_recipes']:,}")
        
        # Load embedding model
        print("\n2. Loading embedding model...")
        self.model = SentenceTransformer(Config.MODEL_NAME)
        print(f"   ✓ Model loaded: {Config.MODEL_NAME}")
        
        # Load recipes
        print("\n3. Loading recipe data...")
        self.recipes_df = pd.read_parquet(Config.RECIPES_PATH)
        print(f"   ✓ Loaded {len(self.recipes_df):,} recipes")
        
        # Load embeddings
        print("\n4. Loading pre-computed embeddings...")
        self.recipe_embeddings = np.load(Config.EMBEDDINGS_PATH)
        print(f"   ✓ Embeddings shape: {self.recipe_embeddings.shape}")
        print(f"   ✓ Size: {self.recipe_embeddings.nbytes / 1024 / 1024:.2f} MB")
        
        # Load recipe IDs
        print("\n5. Loading recipe IDs...")
        self.recipe_ids = np.load(Config.RECIPE_IDS_PATH)
        print(f"   ✓ Recipe IDs loaded: {len(self.recipe_ids):,}")
        
        # Create ID to index mapping
        print("\n6. Building index mapping...")
        self.recipe_id_to_idx = {
            recipe_id: idx 
            for idx, recipe_id in enumerate(self.recipe_ids)
        }
        print(f"   ✓ Index mapping created")
        print(f"   ✓ Embeddings pre-normalized during generation")
        
        print("\n" + "="*60)
        print("✓ System loaded successfully!")
        print("="*60)
        
        # Warm-up query to initialize model
        print("\n7. Warming up model (first query optimization)...")
        warmup_start = time.time()
        _ = self.encode_query("warmup query")
        warmup_time = time.time() - warmup_start
        print(f"   ✓ Model warmed up in {warmup_time*1000:.2f} ms")
        print(f"   ✓ Subsequent queries will be ~15-20x faster!")
        print("="*60)
        
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode user query into embedding vector
        
        Args:
            query: Natural language query string
            
        Returns:
            query_embedding: Normalized embedding vector
        """
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        # Normalize for cosine similarity
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        return query_embedding
    
    def search(self, query: str, top_k: int = 10) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Search for recipes matching the query using semantic similarity
        
        Args:
            query: Natural language query (e.g., "quick healthy dinner")
            top_k: Number of top recommendations to return
            
        Returns:
            indices: Indices of top-k recipes
            similarities: Similarity scores for top-k recipes
            timings: Dictionary with timing breakdowns
        """
        timings = {}
        
        # Time query encoding
        start_time = time.time()
        query_embedding = self.encode_query(query)
        timings['encoding_time'] = time.time() - start_time
        
        # Time similarity computation
        start_time = time.time()
        # Compute cosine similarity (Section 3.4.2)
        # Since embeddings are normalized, dot product = cosine similarity
        similarities = np.dot(self.recipe_embeddings, query_embedding.T).flatten()
        timings['similarity_time'] = time.time() - start_time
        
        # Time sorting
        start_time = time.time()
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        top_similarities = similarities[top_indices]
        timings['sorting_time'] = time.time() - start_time
        
        # Total time
        timings['total_time'] = sum(timings.values())
        
        return top_indices, top_similarities, timings
    
    def recommend(self, query: str, top_k: int = 10, 
                  return_full_recipes: bool = False,
                  show_timing: bool = True) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Get recipe recommendations for a query
        
        Args:
            query: Natural language query
            top_k: Number of recommendations
            return_full_recipes: If True, return all recipe details
            show_timing: If True, print timing information
            
        Returns:
            DataFrame with recommended recipes and similarity scores
            Dictionary with timing information
        """
        # Track overall time
        overall_start = time.time()
        
        # Search
        indices, similarities, search_timings = self.search(query, top_k)
        
        # Time DataFrame construction
        start_time = time.time()
        # Get recipe details
        recommended_recipes = self.recipes_df.iloc[indices].copy()
        recommended_recipes['similarity_score'] = similarities
        recommended_recipes['rank'] = range(1, len(recommended_recipes) + 1)
        
        # Select columns to display
        if return_full_recipes:
            display_cols = recommended_recipes.columns.tolist()
        else:
            display_cols = [
                'rank', 'RecipeId', 'Name', 'similarity_score',
                'RecipeCategory', 'CookTime', 'PrepTime',
                'Calories', 'ProteinContent', 'RecipeServings'
            ]
            # Only include columns that exist
            display_cols = [col for col in display_cols 
                          if col in recommended_recipes.columns]
        
        df_construction_time = time.time() - start_time
        
        # Compile all timings
        timings = {
            **search_timings,
            'df_construction_time': df_construction_time,
            'total_time': time.time() - overall_start
        }
        
        # Print timing information
        if show_timing:
            print(f"\n⏱️  Query Processing Time:")
            print(f"   Query Encoding:    {timings['encoding_time']*1000:6.2f} ms")
            print(f"   Similarity Calc:   {timings['similarity_time']*1000:6.2f} ms")
            print(f"   Result Sorting:    {timings['sorting_time']*1000:6.2f} ms")
            print(f"   DataFrame Build:   {timings['df_construction_time']*1000:6.2f} ms")
            print(f"   {'─'*40}")
            print(f"   TOTAL TIME:        {timings['total_time']*1000:6.2f} ms ({timings['total_time']:.4f} seconds)")
        
        return recommended_recipes[display_cols], timings
    
    def find_similar_recipes(self, recipe_id: int, top_k: int = 10, 
                           show_timing: bool = True) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Find recipes similar to a given recipe
        
        Args:
            recipe_id: ID of the recipe to find similar ones for
            top_k: Number of similar recipes to return
            show_timing: If True, print timing information
            
        Returns:
            DataFrame with similar recipes
            Dictionary with timing information
        """
        overall_start = time.time()
        timings = {}
        
        # Get recipe index
        if recipe_id not in self.recipe_id_to_idx:
            raise ValueError(f"Recipe ID {recipe_id} not found")
        
        recipe_idx = self.recipe_id_to_idx[recipe_id]
        
        # Time embedding retrieval
        start_time = time.time()
        recipe_embedding = self.recipe_embeddings[recipe_idx:recipe_idx+1]
        timings['embedding_retrieval'] = time.time() - start_time
        
        # Time similarity computation
        start_time = time.time()
        similarities = np.dot(self.recipe_embeddings, recipe_embedding.T).flatten()
        timings['similarity_time'] = time.time() - start_time
        
        # Time sorting
        start_time = time.time()
        # Get top-k (excluding the recipe itself)
        top_indices = np.argsort(similarities)[-(top_k+1):-1][::-1]
        top_similarities = similarities[top_indices]
        timings['sorting_time'] = time.time() - start_time
        
        # Time DataFrame construction
        start_time = time.time()
        # Get recipe details
        similar_recipes = self.recipes_df.iloc[top_indices].copy()
        similar_recipes['similarity_score'] = top_similarities
        similar_recipes['rank'] = range(1, len(similar_recipes) + 1)
        
        display_cols = [
            'rank', 'RecipeId', 'Name', 'similarity_score',
            'RecipeCategory', 'CookTime', 'PrepTime'
        ]
        display_cols = [col for col in display_cols 
                       if col in similar_recipes.columns]
        timings['df_construction_time'] = time.time() - start_time
        
        timings['total_time'] = time.time() - overall_start
        
        # Print timing information
        if show_timing:
            print(f"\n⏱️  Similar Recipe Search Time:")
            print(f"   Embedding Retrieval: {timings['embedding_retrieval']*1000:6.2f} ms")
            print(f"   Similarity Calc:     {timings['similarity_time']*1000:6.2f} ms")
            print(f"   Result Sorting:      {timings['sorting_time']*1000:6.2f} ms")
            print(f"   DataFrame Build:     {timings['df_construction_time']*1000:6.2f} ms")
            print(f"   {'─'*40}")
            print(f"   TOTAL TIME:          {timings['total_time']*1000:6.2f} ms ({timings['total_time']:.4f} seconds)")
        
        return similar_recipes[display_cols], timings


# ============================================================================
# INTERACTIVE DEMO
# ============================================================================

def interactive_demo(recommender: RecipeRecommender):
    """
    Interactive command-line demo of the recommendation system
    """
    print("\n" + "="*60)
    print("INTERACTIVE RECIPE RECOMMENDATION DEMO")
    print("="*60)
    print("\nExample queries:")
    print("  - 'quick healthy dinner'")
    print("  - 'high protein breakfast'")
    print("  - 'vegan dessert with chocolate'")
    print("  - 'easy chicken recipes under 30 minutes'")
    print("  - 'low carb lunch ideas'")
    print("\nType 'quit' to exit\n")
    
    while True:
        query = input("Enter your query: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye! 👋")
            break
        
        if not query:
            continue
        
        print(f"\n🔍 Searching for: '{query}'")
        print("-" * 60)
        
        # Get recommendations with timing
        results, timings = recommender.recommend(query, top_k=10, show_timing=True)
        
        # Display results
        print(f"\n📋 Top 10 Recommendations:\n")
        for idx, row in results.iterrows():
            rank = row['rank']
            name = row['Name']
            score = row['similarity_score']
            category = row.get('RecipeCategory', 'N/A')
            
            print(f"{rank}. {name}")
            print(f"   Category: {category}")
            print(f"   Similarity: {score:.4f}")
            
            if 'CookTime' in row and pd.notna(row['CookTime']):
                print(f"   Cook Time: {row['CookTime']}")
            if 'Calories' in row and pd.notna(row['Calories']):
                print(f"   Calories: {row['Calories']:.0f}")
            print()
        
        print("="*60 + "\n")


# ============================================================================
# EXAMPLE QUERIES
# ============================================================================

def run_example_queries(recommender: RecipeRecommender):
    """
    Run example queries to demonstrate the system
    """
    print("\n" + "="*60)
    print("RUNNING EXAMPLE QUERIES")
    print("="*60)
    
    example_queries = [
        "quick healthy dinner",
        "high protein breakfast",
        "vegan dessert",
        "easy chicken recipes",
        "low carb lunch"
    ]
    
    all_timings = []
    
    for query in example_queries:
        print(f"\n{'='*60}")
        print(f"Query: '{query}'")
        print('='*60)
        
        results, timings = recommender.recommend(query, top_k=5, show_timing=True)
        all_timings.append(timings['total_time'])
        
        print("\nTop 5 Results:")
        for idx, row in results.iterrows():
            print(f"\n{row['rank']}. {row['Name']}")
            print(f"   Similarity: {row['similarity_score']:.4f}")
            if 'RecipeCategory' in row:
                print(f"   Category: {row['RecipeCategory']}")
        
        print()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("TIMING SUMMARY")
    print("="*60)
    print(f"Average query time: {np.mean(all_timings)*1000:.2f} ms ({np.mean(all_timings):.4f} seconds)")
    print(f"Minimum query time: {np.min(all_timings)*1000:.2f} ms ({np.min(all_timings):.4f} seconds)")
    print(f"Maximum query time: {np.max(all_timings)*1000:.2f} ms ({np.max(all_timings):.4f} seconds)")
    print(f"Std deviation:      {np.std(all_timings)*1000:.2f} ms")
    print("="*60)


# ============================================================================
# PERFORMANCE BENCHMARKING
# ============================================================================

def benchmark_performance(recommender: RecipeRecommender, num_queries: int = 100):
    """
    Benchmark the recommendation system performance
    
    Args:
        recommender: RecipeRecommender instance
        num_queries: Number of queries to run for benchmarking
    """
    print("\n" + "="*60)
    print(f"PERFORMANCE BENCHMARK - {num_queries} QUERIES")
    print("="*60)
    
    test_queries = [
        "quick healthy dinner",
        "high protein breakfast",
        "vegan dessert",
        "easy chicken recipes",
        "low carb lunch",
        "spicy asian food",
        "italian pasta",
        "chocolate cake",
        "salad with avocado",
        "grilled fish"
    ]
    
    all_timings = {
        'encoding': [],
        'similarity': [],
        'sorting': [],
        'df_construction': [],
        'total': []
    }
    
    print(f"\nRunning {num_queries} queries...")
    start_overall = time.time()
    
    for i in range(num_queries):
        query = test_queries[i % len(test_queries)]
        _, timings = recommender.recommend(query, top_k=10, show_timing=False)
        
        all_timings['encoding'].append(timings['encoding_time'])
        all_timings['similarity'].append(timings['similarity_time'])
        all_timings['sorting'].append(timings['sorting_time'])
        all_timings['df_construction'].append(timings['df_construction_time'])
        all_timings['total'].append(timings['total_time'])
        
        if (i + 1) % 10 == 0:
            print(f"  Completed {i+1}/{num_queries} queries...")
    
    total_benchmark_time = time.time() - start_overall
    
    # Print results
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    
    for component, times in all_timings.items():
        times_ms = np.array(times) * 1000
        print(f"\n{component.upper().replace('_', ' ')}:")
        print(f"  Mean:   {np.mean(times_ms):8.2f} ms")
        print(f"  Median: {np.median(times_ms):8.2f} ms")
        print(f"  Min:    {np.min(times_ms):8.2f} ms")
        print(f"  Max:    {np.max(times_ms):8.2f} ms")
        print(f"  Std:    {np.std(times_ms):8.2f} ms")
    
    print("\n" + "="*60)
    print(f"Total benchmark time: {total_benchmark_time:.2f} seconds")
    print(f"Queries per second:   {num_queries/total_benchmark_time:.2f}")
    print("="*60)


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main function to run the recommendation system"""
    
    # Initialize and load recommender
    recommender = RecipeRecommender()
    recommender.load()
    
    # Menu
    print("\n" + "="*60)
    print("RECOMMENDATION SYSTEM - MAIN MENU")
    print("="*60)
    print("\nChoose an option:")
    print("1. Run example queries")
    print("2. Interactive demo (search with your own queries)")
    print("3. Find similar recipes by Recipe ID")
    print("4. Run performance benchmark")
    print("5. Exit")
    
    choice = input("\nEnter choice (1-5): ").strip()
    
    if choice == '1':
        run_example_queries(recommender)
    elif choice == '2':
        interactive_demo(recommender)
    elif choice == '3':
        recipe_id = input("Enter Recipe ID: ").strip()
        try:
            recipe_id = int(recipe_id)
            results, timings = recommender.find_similar_recipes(
                recipe_id, top_k=10, show_timing=True
            )
            print(f"\nRecipes similar to Recipe ID {recipe_id}:")
            print(results.to_string(index=False))
        except ValueError:
            print("Invalid Recipe ID")
    elif choice == '4':
        num_queries = input("Enter number of queries for benchmark (default 100): ").strip()
        num_queries = int(num_queries) if num_queries else 100
        benchmark_performance(recommender, num_queries)
    elif choice == '5':
        print("\nGoodbye! 👋")
    else:
        print("\nInvalid choice!")
    
    return recommender


if __name__ == "__main__":
    main()