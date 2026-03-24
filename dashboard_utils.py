"""
MobiFall Analytics Dashboard - Utility Functions
=================================================
Helper functions for loading data, models, and generating statistics.
"""

import pandas as pd
import numpy as np
import pickle
import joblib
from pathlib import Path

# Cache for loaded data
_cache = {}

def load_master_data():
    """Load the master dataset with caching."""
    if 'master_data' not in _cache:
        print("Loading master dataset...")
        _cache['master_data'] = pd.read_csv('mobifall_master_dataset.csv')
    return _cache['master_data']

def load_demographics():
    """Load subject demographics."""
    if 'demographics' not in _cache:
        _cache['demographics'] = pd.read_csv('subject_demographics.csv')
    return _cache['demographics']

def load_activities():
    """Load activity mappings."""
    if 'activities' not in _cache:
        _cache['activities'] = pd.read_csv('activity_mapping.csv')
    return _cache['activities']

def load_ml_data():
    """Load ML features dataset."""
    if 'ml_data' not in _cache:
        _cache['ml_data'] = pd.read_csv('models/ml_data.csv')
    return _cache['ml_data']

def load_models():
    """Load all trained ML models."""
    if 'models' not in _cache:
        models = {}
        model_files = {
            'Logistic Regression': 'models/logistic_regression_model',
            'Random Forest': 'models/random_forest_model',
            'Neural Network': 'models/neural_network_model',
            'XGBoost': 'models/xgboost_model'
        }
        
        for name, filepath_base in model_files.items():
            # Try joblib first (better for sklearn), then pickle
            joblib_path = Path(f"{filepath_base}.joblib")
            pickle_path = Path(f"{filepath_base}.pkl")
            
            try:
                if joblib_path.exists():
                    models[name] = joblib.load(joblib_path)
                elif pickle_path.exists():
                    with open(pickle_path, 'rb') as f:
                        models[name] = pickle.load(f)
            except Exception as e:
                print(f"Warning: Could not load {name}: {e}")
                continue
        
        _cache['models'] = models
    return _cache['models']

def load_scaler():
    """Load the feature scaler."""
    if 'scaler' not in _cache:
        joblib_path = Path('models/scaler.joblib')
        pickle_path = Path('models/scaler.pkl')
        
        if joblib_path.exists():
            _cache['scaler'] = joblib.load(joblib_path)
        elif pickle_path.exists():
            with open(pickle_path, 'rb') as f:
                _cache['scaler'] = pickle.load(f)
    return _cache['scaler']

def load_feature_columns():
    """Load feature column names."""
    if 'feature_columns' not in _cache:
        joblib_path = Path('models/feature_columns.joblib')
        pickle_path = Path('models/feature_columns.pkl')
        
        if joblib_path.exists():
            _cache['feature_columns'] = joblib.load(joblib_path)
        elif pickle_path.exists():
            with open(pickle_path, 'rb') as f:
                _cache['feature_columns'] = pickle.load(f)
    return _cache['feature_columns']

def load_results():
    """Load model evaluation results."""
    if 'results' not in _cache:
        joblib_path = Path('models/results.joblib')
        pickle_path = Path('models/results.pkl')
        
        if joblib_path.exists():
            _cache['results'] = joblib.load(joblib_path)
        elif pickle_path.exists():
            with open(pickle_path, 'rb') as f:
                _cache['results'] = pickle.load(f)
    return _cache['results']

def load_test_data():
    """Load test dataset."""
    if 'test_data' not in _cache:
        joblib_path = Path('models/test_data.joblib')
        pickle_path = Path('models/test_data.pkl')
        
        if joblib_path.exists():
            _cache['test_data'] = joblib.load(joblib_path)
        elif pickle_path.exists():
            with open(pickle_path, 'rb') as f:
                _cache['test_data'] = pickle.load(f)
    return _cache['test_data']

def get_dataset_stats(df=None):
    """Calculate key dataset statistics."""
    if df is None:
        df = load_master_data()
    
    stats = {
        'total_records': len(df),
        'total_subjects': df['subject_id'].nunique(),
        'total_activities': df['activity_code'].nunique(),
        'fall_count': len(df[df['is_fall'] == True]),
        'adl_count': len(df[df['is_fall'] == False]),
        'fall_percentage': (len(df[df['is_fall'] == True]) / len(df) * 100),
        'sensors': df['sensor_type'].unique().tolist(),
        'sensor_counts': df['sensor_type'].value_counts().to_dict()
    }
    return stats

def get_subject_stats(subjects_df=None):
    """Calculate subject demographic statistics."""
    if subjects_df is None:
        subjects_df = load_demographics()
    
    stats = {
        'total_subjects': len(subjects_df),
        'male_count': len(subjects_df[subjects_df['gender'] == 'M']),
        'female_count': len(subjects_df[subjects_df['gender'] == 'F']),
        'age_min': int(subjects_df['age'].min()),
        'age_max': int(subjects_df['age'].max()),
        'age_mean': float(subjects_df['age'].mean()),
        'height_mean': float(subjects_df['height'].mean()),
        'weight_mean': float(subjects_df['weight'].mean())
    }
    return stats

def filter_data_by_subject(df, subject_ids):
    """Filter dataset by subject IDs."""
    if subject_ids == 'All':
        return df
    if isinstance(subject_ids, (int, str)):
        subject_ids = [subject_ids]
    return df[df['subject_id'].isin(subject_ids)]

def filter_data_by_activity_type(df, activity_type):
    """Filter dataset by activity type (Fall/ADL)."""
    if activity_type == 'All':
        return df
    is_fall = (activity_type == 'Fall')
    return df[df['is_fall'] == is_fall]

def filter_data_by_sensor(df, sensor_type):
    """Filter dataset by sensor type."""
    if sensor_type == 'All':
        return df
    return df[df['sensor_type'] == sensor_type]

def predict_fall(model, feature_vector, scaler=None):
    """
    Make fall prediction using a trained model.
    
    Args:
        model: Trained sklearn model
        feature_vector: Array of features (20 selected features after feature selection)
        scaler: StandardScaler object (optional)
    
    Returns:
        dict with prediction, probability, and confidence
    """
    if scaler is not None:
        feature_vector = scaler.transform([feature_vector])
    else:
        feature_vector = [feature_vector]
    
    prediction = model.predict(feature_vector)[0]
    probability = model.predict_proba(feature_vector)[0]
    
    return {
        'prediction': 'Fall' if prediction == 1 else 'ADL',
        'fall_probability': float(probability[1]),
        'adl_probability': float(probability[0]),
        'confidence': float(max(probability))
    }

def get_trial_features(ml_data, subject_id, activity_code, trial_no):
    """
    Get feature vector for a specific trial.
    
    Args:
        ml_data: ML features dataframe
        subject_id: Subject ID
        activity_code: Activity code (e.g., 'BSC', 'WAL')
        trial_no: Trial number (1, 2, or 3)
    
    Returns:
        Feature vector array or None if not found
    """
    trial = ml_data[
        (ml_data['subject_id'] == subject_id) &
        (ml_data['activity_code'] == activity_code) &
        (ml_data['trial_no'] == trial_no)
    ]
    
    if len(trial) == 0:
        return None
    
    feature_columns = load_feature_columns()
    return trial[feature_columns].values[0]

def get_sensor_time_series(df, subject_id, activity_code, trial_no, sensor_type, max_points=1000):
    """
    Get time series data for a specific trial and sensor.
    
    Args:
        df: Master dataframe
        subject_id: Subject ID
        activity_code: Activity code
        trial_no: Trial number
        sensor_type: Sensor type ('acc', 'gyro', 'ori')
        max_points: Maximum number of points to return
    
    Returns:
        DataFrame with time series data
    """
    data = df[
        (df['subject_id'] == subject_id) &
        (df['activity_code'] == activity_code) &
        (df['trial_no'] == trial_no) &
        (df['sensor_type'] == sensor_type)
    ].head(max_points)
    
    return data[['timestamp_s', 'x', 'y', 'z', 'magnitude']]

def format_large_number(num):
    """Format large numbers with comma separators."""
    return f"{num:,}"

def format_percentage(value):
    """Format percentage with 1 decimal place."""
    return f"{value:.1f}%"

def format_metric(value, decimals=4):
    """Format metric with specified decimal places."""
    return f"{value:.{decimals}f}"
