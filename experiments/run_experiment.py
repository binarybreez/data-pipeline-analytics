import yaml
import json
import os
from datetime import datetime
from sklearn.model_selection import train_test_split
import joblib

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import setup_logger
from data_ingestion.fetch_data import DataFetcher
from preprocessing.text_preprocessing import TextPreprocessor
from models.baseline_classifier import BaselineClassifier

class ExperimentRunner:
    """
    Main experiment runner with full tracking.
    """
    
    def __init__(self, config_path):
        self.config = self._load_config(config_path)
        self.logger = setup_logger(
            name=self.config['experiment']['name'],
            level=self.config['logging']['level']
        )
        self.experiment_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = f"outputs/{self.experiment_id}"
        os.makedirs(self.output_dir, exist_ok=True)
        
    def _load_config(self, config_path):
        """Load experiment configuration."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def run(self):
        """
        Run complete experiment pipeline.
        """
        self.logger.info("="*50)
        self.logger.info(f"Starting Experiment: {self.config['experiment']['name']}")
        self.logger.info(f"Experiment ID: {self.experiment_id}")
        self.logger.info("="*50)
        
        # Step 1: Data Ingestion
        self.logger.info("\n### STEP 1: DATA INGESTION ###")
        fetcher = DataFetcher(self.logger)
        
        if self.config['data']['source'] == 'sklearn_20newsgroups':
            df = fetcher.fetch_sklearn_dataset(
                categories=self.config['data']['categories']
            )
        else:
            raise ValueError(f"Unknown data source: {self.config['data']['source']}")
        
        # Save raw data
        df.to_csv(f"{self.output_dir}/raw_data.csv", index=False)
        
        # Step 2: Preprocessing
        self.logger.info("\n### STEP 2: PREPROCESSING ###")
        preprocessor = TextPreprocessor(self.config['preprocessing']['text'], self.logger)
        df = preprocessor.preprocess_dataframe(df, text_col='text')
        
        # Save preprocessed data
        df.to_csv(f"{self.output_dir}/preprocessed_data.csv", index=False)
        
        # Step 3: Train-Test Split
        self.logger.info("\n### STEP 3: TRAIN-TEST SPLIT ###")
        X_train_text, X_test_text, y_train, y_test = train_test_split(
            df['cleaned_text'].values,
            df['label'].values,
            test_size=self.config['data']['test_size'],
            random_state=self.config['experiment']['seed'],
            stratify=df['label'].values
        )
        
        self.logger.info(f"Train size: {len(X_train_text)}, Test size: {len(X_test_text)}")
        
        # Step 4: Vectorization
        self.logger.info("\n### STEP 4: VECTORIZATION ###")
        X_train = preprocessor.vectorize(X_train_text, fit=True)
        X_test = preprocessor.vectorize(X_test_text, fit=False)
        
        # Save vectorizer
        joblib.dump(preprocessor.vectorizer, f"{self.output_dir}/vectorizer.pkl")
        
        # Step 5: Model Training
        self.logger.info("\n### STEP 5: MODEL TRAINING ###")
        classifier = BaselineClassifier(
            model_type=self.config['model']['type'],
            params=self.config['model']['params'],
            logger=self.logger
        )
        classifier.train(X_train, y_train)
        
        # Save model
        joblib.dump(classifier.model, f"{self.output_dir}/model.pkl")
        
        # Step 6: Evaluation
        self.logger.info("\n### STEP 6: EVALUATION ###")
        target_names = df['label_name'].unique().tolist()
        results = classifier.evaluate(X_test, y_test, target_names=target_names)
        
        # Step 7: Error Analysis
        if self.config['logging']['save_errors']:
            self.logger.info("\n### STEP 7: ERROR ANALYSIS ###")
            errors = classifier.analyze_errors(X_test, y_test, X_test_text, top_n=10)
            results['error_examples'] = errors
            
            # Save errors
            with open(f"{self.output_dir}/error_analysis.json", 'w') as f:
                json.dump(errors, f, indent=2)
        
        # Step 8: Save Results
        self.logger.info("\n### STEP 8: SAVING RESULTS ###")
        experiment_summary = {
            'experiment_id': self.experiment_id,
            'config': self.config,
            'results': {
                'accuracy': results['accuracy'],
                'classification_report': results['classification_report']
            },
            'data_stats': {
                'total_samples': len(df),
                'train_samples': len(X_train_text),
                'test_samples': len(X_test_text),
                'num_features': X_train.shape[1]
            }
        }
        
        with open(f"{self.output_dir}/experiment_summary.json", 'w') as f:
            json.dump(experiment_summary, f, indent=2)
        
        self.logger.info(f"\nExperiment completed! Results saved to: {self.output_dir}")
        self.logger.info(f"Final Accuracy: {results['accuracy']:.4f}")
        
        return results

if __name__ == "__main__":
    config_path = "config/experiment_config.yaml"
    
    runner = ExperimentRunner(config_path)
    results = runner.run()
