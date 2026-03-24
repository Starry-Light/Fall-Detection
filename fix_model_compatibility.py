"""
Fix model compatibility issues by re-saving with joblib instead of pickle.
This resolves NumPy version compatibility problems.
"""

import pickle
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("🔧 Fixing model compatibility issues...")
print("=" * 60)

models_dir = Path('models')

# Models to convert
model_files = [
    'logistic_regression_model.pkl',
    'random_forest_model.pkl',
    'neural_network_model.pkl',
    'xgboost_model.pkl',
    'scaler.pkl',
    'feature_columns.pkl',
    'results.pkl'
]

for model_file in model_files:
    filepath = models_dir / model_file
    
    if filepath.exists():
        try:
            print(f"\n📦 Processing: {model_file}")
            
            # Try to load with pickle
            try:
                with open(filepath, 'rb') as f:
                    obj = pickle.load(f)
                print(f"  ✅ Loaded successfully with pickle")
            except Exception as e:
                print(f"  ⚠️  Pickle load failed: {str(e)[:80]}")
                print(f"  ⏭️  Skipping {model_file}")
                continue
            
            # Save with joblib
            joblib_filepath = filepath.with_suffix('.joblib')
            joblib.dump(obj, joblib_filepath, compress=3)
            print(f"  ✅ Re-saved as: {joblib_filepath.name}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)[:80]}")
    else:
        print(f"\n⚠️  File not found: {model_file}")

print("\n" + "=" * 60)
print("✅ Model compatibility fix complete!")
print("\nℹ️  Models have been saved in .joblib format for better compatibility.")
print("ℹ️  Update dashboard_utils.py to use joblib.load() instead of pickle.load()")
