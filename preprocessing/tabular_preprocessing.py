import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class TabularPreprocessor:
    """
    Tabular data preprocessing.
    """
    
    def __init__(self, logger):
        self.logger = logger
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def handle_missing_values(self, df, strategy='mean'):
        """
        Handle missing values in dataframe.
        """
        self.logger.info("Handling missing values...")
        
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            self.logger.info(f"Missing values:\n{missing_counts[missing_counts > 0]}")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if strategy == 'mean':
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        elif strategy == 'median':
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        elif strategy == 'drop':
            df = df.dropna()
        
        return df
    
    def encode_categorical(self, df, categorical_cols):
        """
        Encode categorical variables.
        """
        self.logger.info(f"Encoding categorical columns: {categorical_cols}")
        
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def compute_statistics(self, df):
        """
        Compute basic statistics.
        """
        self.logger.info("\n=== Data Statistics ===")
        self.logger.info(f"Shape: {df.shape}")
        self.logger.info(f"\nData types:\n{df.dtypes}")
        self.logger.info(f"\nBasic stats:\n{df.describe()}")
        
        return df.describe().to_dict()
