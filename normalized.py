"""
One-time script to normalize existing embeddings
Run this once, then you can delete this file
"""
import numpy as np
import json
import os
from datetime import datetime

# Paths
EMBEDDINGS_PATH = "./embeddings/recipe_embeddings.npy"
NORMALIZED_PATH = "./embeddings/recipe_embeddings_normalized.npy"
BACKUP_PATH = "./embeddings/recipe_embeddings_backup.npy"
METADATA_PATH = "./embeddings/embedding_metadata.json"

def normalize_embeddings():
    """Normalize existing embeddings and save"""
    
    print("="*60)
    print("NORMALIZING EXISTING EMBEDDINGS")
    print("="*60)
    
    # Load existing embeddings
    print("\n1. Loading existing embeddings...")
    embeddings = np.load(EMBEDDINGS_PATH)
    print(f"   ✓ Loaded: {embeddings.shape}")
    print(f"   ✓ Size: {embeddings.nbytes / 1024 / 1024:.2f} MB")
    
    # Check if already normalized
    print("\n2. Checking normalization status...")
    norms = np.linalg.norm(embeddings, axis=1)
    mean_norm = norms.mean()
    std_norm = norms.std()
    
    print(f"   Mean norm: {mean_norm:.6f}")
    print(f"   Std norm: {std_norm:.6f}")
    
    if abs(mean_norm - 1.0) < 0.01 and std_norm < 0.01:
        print("   ⚠ Embeddings appear to already be normalized!")
        response = input("   Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("   Exiting...")
            return
    
    # Backup original
    print("\n3. Creating backup...")
    np.save(BACKUP_PATH, embeddings)
    print(f"   ✓ Backup saved to: {BACKUP_PATH}")
    
    # Normalize
    print("\n4. Normalizing embeddings...")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_normalized = embeddings / norms
    print(f"   ✓ Normalized")
    
    # Verify normalization
    print("\n5. Verifying normalization...")
    new_norms = np.linalg.norm(embeddings_normalized, axis=1)
    print(f"   Mean norm: {new_norms.mean():.6f} (should be ~1.0)")
    print(f"   Std norm: {new_norms.std():.6f} (should be ~0.0)")
    print(f"   Min norm: {new_norms.min():.6f}")
    print(f"   Max norm: {new_norms.max():.6f}")
    
    # Save normalized embeddings
    print("\n6. Saving normalized embeddings...")
    np.save(NORMALIZED_PATH, embeddings_normalized)
    print(f"   ✓ Saved to: {NORMALIZED_PATH}")
    
    # Replace original with normalized
    print("\n7. Replacing original embeddings...")
    os.replace(NORMALIZED_PATH, EMBEDDINGS_PATH)
    print(f"   ✓ Original replaced with normalized version")
    
    # Update metadata
    print("\n8. Updating metadata...")
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    
    metadata['normalized'] = True
    metadata['normalization_date'] = datetime.now().isoformat()
    
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"   ✓ Metadata updated")
    
    print("\n" + "="*60)
    print("✓ NORMALIZATION COMPLETE!")
    print("="*60)
    print(f"\nFiles:")
    print(f"  - Original backup: {BACKUP_PATH}")
    print(f"  - Normalized embeddings: {EMBEDDINGS_PATH}")
    print("\nYou can now:")
    print("  1. Remove normalization code from recommendation_system.py")
    print("  2. Delete this script (normalize_embeddings.py)")
    print("  3. Delete the backup file once you verify everything works")

if __name__ == "__main__":
    normalize_embeddings()