"""
Script to train multiple machine learning models for sentiment classification.
Trains Naive Bayes, Logistic Regression, and SVM models.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib
import os
from preprocessing import TextPreprocessor

def load_data():
    """Load the product reviews dataset."""
    if not os.path.exists('data/product_reviews.csv'):
        print("Dataset not found. Please run download_dataset.py first.")
        return None
    
    df = pd.read_csv('data/product_reviews.csv')
    print(f"Loaded {len(df)} reviews")
    return df

def prepare_data(df):
    """Preprocess the data and split into train/test sets."""
    print("Preprocessing data...")
    preprocessor = TextPreprocessor()
    
    # Preprocess reviews
    df['processed_text'] = preprocessor.preprocess_batch(df['review_text'])
    
    # Remove empty processed texts
    df = df[df['processed_text'].str.len() > 0]
    
    # Split features and labels
    X = df['processed_text'].values
    y = df['sentiment'].values
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test

def vectorize_text(X_train, X_test, vectorizer_type='tfidf'):
    """
    Convert text to numerical vectors.
    
    Args:
        X_train: Training text data
        X_test: Test text data
        vectorizer_type: 'tfidf' or 'count'
    
    Returns:
        Vectorized training and test data, and the vectorizer
    """
    print(f"Vectorizing text using {vectorizer_type}...")
    
    if vectorizer_type == 'tfidf':
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    else:
        vectorizer = CountVectorizer(max_features=5000, ngram_range=(1, 2))
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    return X_train_vec, X_test_vec, vectorizer

def train_model(model, model_name, X_train, X_test, y_train, y_test):
    """Train a model and evaluate it."""
    print(f"\nTraining {model_name}...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"{model_name} Results:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    return model, {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'y_pred': y_pred,
        'y_test': y_test
    }

def main():
    """Main function to train all models."""
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Vectorize text
    X_train_vec, X_test_vec, vectorizer = vectorize_text(X_train, X_test, vectorizer_type='tfidf')
    
    # Save vectorizer
    os.makedirs('models', exist_ok=True)
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    print("\nVectorizer saved to models/vectorizer.pkl")
    
    # Initialize models
    models = {
        'Naive Bayes': MultinomialNB(alpha=1.0),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(kernel='linear', random_state=42, probability=True)
    }
    
    # Train and evaluate each model
    results = {}
    best_model = None
    best_score = 0
    
    for model_name, model in models.items():
        trained_model, metrics = train_model(
            model, model_name, X_train_vec, X_test_vec, y_train, y_test
        )
        results[model_name] = {
            'model': trained_model,
            'metrics': metrics
        }
        
        # Track best model
        if metrics['f1_score'] > best_score:
            best_score = metrics['f1_score']
            best_model = model_name
    
    # Save all models
    print(f"\nSaving models...")
    for model_name, result in results.items():
        model_path = f'models/{model_name.lower().replace(" ", "_")}.pkl'
        joblib.dump(result['model'], model_path)
        print(f"  Saved {model_name} to {model_path}")
    
    # Save best model separately for easy access
    best_model_path = 'models/best_model.pkl'
    joblib.dump(results[best_model]['model'], best_model_path)
    print(f"\nBest model ({best_model}) saved to {best_model_path}")
    
    # Save results summary
    results_summary = {
        name: {
            'accuracy': res['metrics']['accuracy'],
            'precision': res['metrics']['precision'],
            'recall': res['metrics']['recall'],
            'f1_score': res['metrics']['f1_score']
        }
        for name, res in results.items()
    }
    
    import json
    with open('models/results_summary.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print("\nTraining completed!")
    print(f"Best model: {best_model} (F1-Score: {best_score:.4f})")

if __name__ == "__main__":
    main()

