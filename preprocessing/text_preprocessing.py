import pandas as pd
import numpy as np
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
import re

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords

class TextPreprocessor:
    """
    Text preprocessing pipeline.
    """
    
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.vectorizer = None
        self.stop_words = stopwords.words('english') if config.get('remove_stopwords', True) else None
        
    def clean_text(self, text):
        """
        Basic text cleaning.
        """
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        if self.config.get('lowercase', True):
            text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def preprocess_dataframe(self, df, text_col='text'):
        """
        Preprocess all text in dataframe.
        """
        self.logger.info("Starting text preprocessing...")
        
        # Clean text
        df['cleaned_text'] = df[text_col].apply(self.clean_text)
        
        # Basic statistics
        df['text_length'] = df['cleaned_text'].apply(len)
        df['word_count'] = df['cleaned_text'].apply(lambda x: len(x.split()))
        
        self.logger.info(f"Average text length: {df['text_length'].mean():.2f}")
        self.logger.info(f"Average word count: {df['word_count'].mean():.2f}")
        
        # Remove empty texts
        original_len = len(df)
        df = df[df['cleaned_text'].str.len() > 0].reset_index(drop=True)
        self.logger.info(f"Removed {original_len - len(df)} empty samples")
        
        return df
    
    def vectorize(self, texts, fit=True):
        """
        Convert texts to TF-IDF features.
        """
        self.logger.info("Vectorizing text data...")
        
        if fit:
            self.vectorizer = TfidfVectorizer(
                max_features=self.config.get('max_features', 5000),
                ngram_range=tuple(self.config.get('ngram_range', [1, 2])),
                stop_words=self.stop_words
            )
            X = self.vectorizer.fit_transform(texts)
            self.logger.info(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        else:
            if self.vectorizer is None:
                raise ValueError("Vectorizer not fitted. Call vectorize with fit=True first.")
            X = self.vectorizer.transform(texts)
        
        self.logger.info(f"Feature matrix shape: {X.shape}")
        return X
