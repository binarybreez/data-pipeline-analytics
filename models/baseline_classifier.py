from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
import pandas as pd

class BaselineClassifier:
    """
    Baseline classification models.
    """
    
    def __init__(self, model_type, params, logger):
        self.model_type = model_type
        self.params = params
        self.logger = logger
        self.model = self._init_model()
        
    def _init_model(self):
        """
        Initialize model based on type.
        """
        self.logger.info(f"Initializing {self.model_type} model")
        
        if self.model_type == 'logistic_regression':
            return LogisticRegression(**self.params, random_state=42)
        elif self.model_type == 'svm':
            return SVC(**self.params, random_state=42)
        elif self.model_type == 'naive_bayes':
            return MultinomialNB(**self.params)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train):
        """
        Train the model.
        """
        self.logger.info("Training model...")
        self.model.fit(X_train, y_train)
        self.logger.info("Training complete")
        
    def predict(self, X_test):
        """
        Make predictions.
        """
        return self.model.predict(X_test)
    
    def evaluate(self, X_test, y_test, target_names=None):
        """
        Evaluate model performance.
        """
        self.logger.info("Evaluating model...")
        
        y_pred = self.predict(X_test)
        
        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        self.logger.info(f"Accuracy: {accuracy:.4f}")
        
        # Classification report
        report = classification_report(y_test, y_pred, target_names=target_names, 
                                      output_dict=True, zero_division=0)
        self.logger.info(f"\n{classification_report(y_test, y_pred, target_names=target_names, zero_division=0)}")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        self.logger.info(f"\nConfusion Matrix:\n{cm}")
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred.tolist()
        }
    
    def analyze_errors(self, X_test, y_test, texts, top_n=10):
        """
        Analyze misclassified examples.
        """
        self.logger.info(f"Analyzing top {top_n} errors...")
        
        y_pred = self.predict(X_test)
        errors = y_pred != y_test
        
        error_indices = np.where(errors)[0]
        
        if len(error_indices) == 0:
            self.logger.info("No errors found!")
            return []
        
        # Get error examples
        error_examples = []
        for idx in error_indices[:top_n]:
            error_examples.append({
                'text': texts[idx][:200],  # First 200 chars
                'true_label': int(y_test[idx]),
                'predicted_label': int(y_pred[idx])
            })
        
        return error_examples
