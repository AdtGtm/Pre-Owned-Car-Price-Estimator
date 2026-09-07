from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np
# 1. Custom Cleaner (Your exact anomaly fixes)
class DataCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X_df = pd.DataFrame(X).copy() if not isinstance(X, pd.DataFrame) else X.copy()
        X = X.copy()
        # Normalize column names to lowercase and strip spaces to prevent mismatch
        X.columns = [str(col).strip().lower().replace(' ', '_') for col in X.columns]
        # Define default fallback values for your expected columns
        defaults = {
            'brand': 'Unknown',
            'model': 'Unknown',
            'fuel_type': 'Petrol',
            'transmission_type': 'Manual',
            'seller_type': 'Individual',
            'km_driven': 45000.0,
            'engine': 1200.0,
            'max_power': 88.0,
            'seats': 5.0,
            'vehicle_age': 5.0,
            'mileage': 20.0
        }
        # If a column is missing entirely or has nulls, fill it
        for col, default_val in defaults.items():
            if col not in X.columns: #if column is not input
                X[col] = default_val
            else: #if given columns but with null values
                X[col] = X[col].fillna(default_val)
        #irrelevant column drops
        X = X.drop(columns=['MyUnknownColumn', 'car_name'], errors='ignore')
        # Fixing seats anomaly
        if 'seats' in X.columns:
            X['seats'] = X['seats'].replace(0, 5)
        #normalizing the values in the categorical cols
        categorical_cols = ['brand', 'model', 'fuel_type', 'transmission_type', 'seller_type']
        for col in categorical_cols:
            if col in X_df.columns:
                X_df[col] = X_df[col].astype(str).str.strip().str.lower()
        return X_df
        
# 2. Custom Feature Engineering
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.bins_ = None
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        X_df['power_per_cc'] = X_df['max_power'] / X_df['engine']
        _, self.bins_ = pd.qcut(X_df['power_per_cc'], q=3, retbins=True, duplicates='drop')
        return self
    def transform(self, X):
        X = X.copy()
        X['power_per_cc'] = X['max_power'] / X['engine']
        X['performance_category'] = pd.cut(X['power_per_cc'],bins=self.bins_, labels=['Low', 'Medium', 'High'][:len(self.bins_)-1], 
            include_lowest=True,duplicates='drop')
        return X

# 3. Custom Outlier Capper (Learned from training data only to prevent leakage)
class OutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns
        self.bounds = {}
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in self.columns:
            if col in X_df.columns:
                q1, q3 = X_df[col].quantile(0.25), X_df[col].quantile(0.75)
                iqr = q3 - q1
                self.bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return self
    def transform(self, X):
        X_df = pd.DataFrame(X).copy() if not isinstance(X, pd.DataFrame) else X.copy()
        for col, (lower, upper) in self.bounds.items():
            if col in X_df.columns:
                X_df[col] = X_df[col].clip(lower, upper)
        return X_df
