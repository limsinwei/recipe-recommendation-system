"""
Data Preprocessing Pipeline for AI-Powered Recipe Recommendation System
Based on the research methodology using semantic embeddings and intent-driven retrieval
"""
# preprocessing.py
import pandas as pd
import numpy as np
import re
from html import unescape
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA LOADING
# ============================================================================

def load_data(recipes_path, reviews_path):
    """
    Load recipes and reviews datasets (Parquet only)
    """
    print("Loading Parquet datasets...")

    try:
        recipes_df = pd.read_parquet(recipes_path)
        print(f"✓ Recipes loaded: {len(recipes_df)} rows")
    except Exception as e:
        print(f"Error loading recipes parquet: {e}")
        return None, None

    try:
        reviews_df = pd.read_parquet(reviews_path)
        print(f"✓ Reviews loaded: {len(reviews_df)} rows")
    except Exception as e:
        print(f"Error loading reviews parquet: {e}")
        return None, None

    return recipes_df, reviews_df



# ============================================================================
# 2. HTML ENTITY CLEANING
# ============================================================================

def clean_html_entities(text):
    """
    Convert HTML entities like &ldquo; to their proper characters
    Handles strings, lists, and arrays
    """
    # Handle NaN/None
    if text is None:
        return text
    
    # Check if it's a scalar value (not array/series)
    try:
        if pd.isna(text):
            return text
    except (ValueError, TypeError):
        # If pd.isna fails, it's likely an array/list
        pass
    
    # Handle lists/arrays (like Keywords, Images columns)
    if isinstance(text, (list, np.ndarray)):
        return text  # Return as-is, don't process
    
    # Handle strings
    if isinstance(text, str):
        # Unescape HTML entities
        text = unescape(text)
        # Remove any remaining HTML tags
        text = re.sub(r'<[^>]+>', '', text)
    
    return text


def clean_text_columns(df, text_columns):
    """
    Clean HTML entities from specified text columns
    """
    print("\nCleaning HTML entities...")
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].apply(clean_html_entities)
            print(f"  ✓ Cleaned {col}")
    return df


# ============================================================================
# 3. DASH-ONLY NAME DETECTION AND REMOVAL
# ============================================================================

def is_dash_only(text):
    """
    Check if text contains only dashes, spaces, and punctuation
    """
    if pd.isna(text):
        return True
    text_str = str(text).strip()
    if not text_str:
        return True
    # Remove spaces, dashes, and common punctuation
    cleaned = re.sub(r'[\s\-_.,;:!?()[\]{}]', '', text_str)
    return len(cleaned) == 0


def remove_dash_only_names(df, name_column='Name'):
    """
    Remove rows where name contains only dashes/punctuation
    """
    print("\nRemoving dash-only recipe names...")
    initial_count = len(df)
    df = df[~df[name_column].apply(is_dash_only)]
    removed = initial_count - len(df)
    print(f"  ✓ Removed {removed} rows with dash-only names")
    return df


# ============================================================================
# 4. ESSENTIAL COLUMN VALIDATION
# ============================================================================

def drop_missing_essential_columns(df, essential_columns, dataset_name):
    """
    Drop rows with missing values in essential columns
    """
    print(f"\nChecking essential columns for {dataset_name}...")
    initial_count = len(df)
    
    for col in essential_columns:
        if col in df.columns:
            before = len(df)
            df = df.dropna(subset=[col])
            removed = before - len(df)
            if removed > 0:
                print(f"  ✓ Removed {removed} rows with missing {col}")
    
    total_removed = initial_count - len(df)
    print(f"  → Total rows removed: {total_removed}")
    return df


# ============================================================================
# 5. RECIPE-SPECIFIC PREPROCESSING
# ============================================================================

def preprocess_recipes(recipes_df):
    """
    Complete preprocessing pipeline for recipes dataset
    """
    print("\n" + "="*60)
    print("PREPROCESSING RECIPES DATASET")
    print("="*60)
    
    # Essential columns for recipe recommendation
    essential_columns = [
        'RecipeId',
        'Name',
        'RecipeIngredientParts',
        'RecipeInstructions'
    ]
    
    # Text columns that may contain HTML entities (string columns only)
    text_columns = [
        'Name',
        'Description',
        'RecipeCategory',
        'RecipeInstructions'
    ]
    
    # Note: Keywords, Images, RecipeIngredientParts may be lists/arrays
    # They will be handled separately if needed
    
    # Clean HTML entities
    recipes_df = clean_text_columns(recipes_df, text_columns)
    
    # Remove dash-only names
    recipes_df = remove_dash_only_names(recipes_df, 'Name')
    
    # Drop rows with missing essential columns
    recipes_df = drop_missing_essential_columns(recipes_df, essential_columns, 'Recipes')
    
    # Additional cleaning: remove duplicate RecipeIds
    print("\nRemoving duplicate RecipeIds...")
    initial_count = len(recipes_df)
    recipes_df = recipes_df.drop_duplicates(subset=['RecipeId'], keep='first')
    removed = initial_count - len(recipes_df)
    print(f"  ✓ Removed {removed} duplicate recipes")
    
    return recipes_df


# ============================================================================
# 6. REVIEW-SPECIFIC PREPROCESSING
# ============================================================================

def preprocess_reviews(reviews_df):
    """
    Complete preprocessing pipeline for reviews dataset
    """
    print("\n" + "="*60)
    print("PREPROCESSING REVIEWS DATASET")
    print("="*60)
    
    # Essential columns for review-based evaluation
    essential_columns = [
        'ReviewId',
        'RecipeId',
        'Review',
        'Rating'
    ]
    
    # Text columns that may contain HTML entities
    text_columns = ['Review', 'AuthorName']
    
    # Clean HTML entities
    reviews_df = clean_text_columns(reviews_df, text_columns)
    
    # Drop rows with missing essential columns
    reviews_df = drop_missing_essential_columns(reviews_df, essential_columns, 'Reviews')
    
    # Additional cleaning: remove duplicate ReviewIds
    print("\nRemoving duplicate ReviewIds...")
    initial_count = len(reviews_df)
    reviews_df = reviews_df.drop_duplicates(subset=['ReviewId'], keep='first')
    removed = initial_count - len(reviews_df)
    print(f"  ✓ Removed {removed} duplicate reviews")
    
    # Remove reviews with empty text
    print("\nRemoving empty reviews...")
    initial_count = len(reviews_df)
    reviews_df = reviews_df[reviews_df['Review'].str.strip().str.len() > 0]
    removed = initial_count - len(reviews_df)
    print(f"  ✓ Removed {removed} empty reviews")
    
    return reviews_df


# ============================================================================
# 7. RECIPE TEXT CONSTRUCTION (for embedding)
# ============================================================================

def safe_to_string(value):
    """
    Safely convert any value to string, handling lists, arrays, and None
    """
    if value is None:
        return ""
    
    try:
        if pd.isna(value):
            return ""
    except (ValueError, TypeError):
        pass
    
    if isinstance(value, (list, np.ndarray)):
        # Convert list to space-separated string
        # Remove brackets and clean up
        str_val = ' '.join(str(item) for item in value if item)
        # Clean up HTML entities in the string
        return unescape(str_val)
    
    if isinstance(value, str):
        return unescape(value)
    
    return str(value)


def construct_recipe_text(row):
    """
    Construct unified recipe text as per methodology:
    Recipe Text = Title + Category + Ingredients + Instructions
    """
    components = []
    
    # Helper to safely check and add components
    def add_component(key):
        value = row.get(key)
        if value is not None:
            try:
                # Try pd.notna for scalar values
                if not pd.isna(value):
                    text = safe_to_string(value)
                    if text:  # Only add non-empty strings
                        components.append(text)
            except (ValueError, TypeError):
                # For arrays/lists, just convert
                text = safe_to_string(value)
                if text:
                    components.append(text)
    
    # Add components in order
    add_component('Name')
    add_component('RecipeCategory')
    add_component('Keywords')
    add_component('RecipeIngredientParts')
    add_component('RecipeInstructions')
    
    # Join with spaces and clean up extra whitespace
    recipe_text = ' '.join(components)
    recipe_text = re.sub(r'\s+', ' ', recipe_text).strip()
    
    return recipe_text


def add_recipe_text_column(recipes_df):
    """
    Add a unified recipe_text column for embedding generation
    """
    print("\nConstructing recipe text for embeddings...")
    recipes_df['recipe_text'] = recipes_df.apply(construct_recipe_text, axis=1)
    print(f"  ✓ Recipe text column created")
    return recipes_df


# ============================================================================
# 8. DATA QUALITY REPORT
# ============================================================================

def generate_quality_report(recipes_df, reviews_df):
    """
    Generate data quality report
    """
    print("\n" + "="*60)
    print("DATA QUALITY REPORT")
    print("="*60)
    
    print("\nRECIPES DATASET:")
    print(f"  Total recipes: {len(recipes_df)}")
    print(f"  Unique RecipeIds: {recipes_df['RecipeId'].nunique()}")
    print(f"  Recipes with reviews: {recipes_df['RecipeId'].isin(reviews_df['RecipeId']).sum()}")
    print(f"  Avg recipe text length: {recipes_df['recipe_text'].str.len().mean():.0f} chars")
    
    print("\nREVIEWS DATASET:")
    print(f"  Total reviews: {len(reviews_df)}")
    print(f"  Unique ReviewIds: {reviews_df['ReviewId'].nunique()}")
    print(f"  Unique recipes reviewed: {reviews_df['RecipeId'].nunique()}")
    print(f"  Avg review length: {reviews_df['Review'].str.len().mean():.0f} chars")
    print(f"  Rating distribution:")
    print(reviews_df['Rating'].value_counts().sort_index())


# ============================================================================
# 9. MAIN PREPROCESSING PIPELINE
# ============================================================================

def main_preprocessing_pipeline(recipes_path, reviews_path, output_dir='./processed_data'):
    """
    Execute complete preprocessing pipeline
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    recipes_df, reviews_df = load_data(recipes_path, reviews_path)
    if recipes_df is None or reviews_df is None:
        return None, None
    
    # Preprocess recipes
    recipes_df = preprocess_recipes(recipes_df)
    
    # Preprocess reviews
    reviews_df = preprocess_reviews(reviews_df)
    
    # Filter reviews to only include recipes that exist in cleaned dataset
    print("\nFiltering reviews to match cleaned recipes...")
    initial_count = len(reviews_df)
    reviews_df = reviews_df[reviews_df['RecipeId'].isin(recipes_df['RecipeId'])]
    removed = initial_count - len(reviews_df)
    print(f"  ✓ Removed {removed} reviews for deleted recipes")
    
    # Add recipe text column
    recipes_df = add_recipe_text_column(recipes_df)
    
    # Generate quality report
    generate_quality_report(recipes_df, reviews_df)
    
    # Save processed data
    print("\n" + "="*60)
    print("SAVING PROCESSED DATA")
    print("="*60)
    
    recipes_output = os.path.join(output_dir, 'recipes_processed.parquet')
    reviews_output = os.path.join(output_dir, 'reviews_processed.parquet')
    
    recipes_df.to_parquet(recipes_output, index=False)
    print(f"  ✓ Saved recipes to: {recipes_output}")
    
    reviews_df.to_parquet(reviews_output, index=False)
    print(f"  ✓ Saved reviews to: {reviews_output}")
    
    # Also save as CSV for easy inspection
    recipes_df.to_csv(os.path.join(output_dir, 'recipes_processed.csv'), index=False)
    reviews_df.to_csv(os.path.join(output_dir, 'reviews_processed.csv'), index=False)
    print(f"  ✓ CSV versions also saved")
    
    return recipes_df, reviews_df


# ============================================================================
# 10. USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    # Example usage - adjust paths as needed
    RECIPES_PATH = "recipes.parquet"  # or "recipes.csv"
    REVIEWS_PATH = "reviews.parquet"  # or "reviews.csv"
    
    recipes_df, reviews_df = main_preprocessing_pipeline(
        recipes_path=RECIPES_PATH,
        reviews_path=REVIEWS_PATH,
        output_dir='./processed_data'
    )
    
    print("\n✓ Preprocessing complete!")
    print("\nNext steps:")
    print("1. Generate embeddings for recipe_text using Sentence-BERT or BGE-M3")
    print("2. Store embeddings in vector database or numpy array")
    print("3. Implement semantic similarity search")
    print("4. Evaluate using Review-as-Query methodology")