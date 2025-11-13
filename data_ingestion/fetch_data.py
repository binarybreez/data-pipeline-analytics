import requests
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.datasets import fetch_20newsgroups
import os

class DataFetcher:
    """
    Handles data ingestion from multiple sources.
    """
    
    def __init__(self, logger):
        self.logger = logger
        
    def fetch_sklearn_dataset(self, categories=None, subset='all'):
        """
        Fetch 20 newsgroups dataset from sklearn.
        """
        self.logger.info(f"Fetching 20 newsgroups dataset with categories: {categories}")
        
        if subset == 'all':
            train_data = fetch_20newsgroups(subset='train', categories=categories, 
                                           shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes'))
            test_data = fetch_20newsgroups(subset='test', categories=categories, 
                                          shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes'))
            
            # Combine
            data = {
                'text': list(train_data.data) + list(test_data.data),
                'label': list(train_data.target) + list(test_data.target),
                'label_name': [train_data.target_names[i] for i in train_data.target] + 
                             [test_data.target_names[i] for i in test_data.target]
            }
        else:
            dataset = fetch_20newsgroups(subset=subset, categories=categories, 
                                        shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes'))
            data = {
                'text': dataset.data,
                'label': dataset.target,
                'label_name': [dataset.target_names[i] for i in dataset.target]
            }
        
        df = pd.DataFrame(data)
        self.logger.info(f"Fetched {len(df)} samples")
        return df
    
    def fetch_csv(self, filepath, text_col='text', label_col='label'):
        """
        Load data from CSV file.
        """
        self.logger.info(f"Loading CSV from: {filepath}")
        df = pd.read_csv(filepath)
        self.logger.info(f"Loaded {len(df)} samples")
        return df
    
    def scrape_web_data(self, url, text_selector='p', save_path=None):
        """
        Simple web scraper for demonstration.
        """
        self.logger.info(f"Scraping data from: {url}")
        
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            texts = [p.get_text().strip() for p in soup.find_all(text_selector)]
            
            df = pd.DataFrame({'text': texts})
            
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                df.to_csv(save_path, index=False)
                self.logger.info(f"Saved scraped data to: {save_path}")
            
            self.logger.info(f"Scraped {len(df)} text samples")
            return df
        
        except Exception as e:
            self.logger.error(f"Error scraping {url}: {str(e)}")
            return pd.DataFrame()
