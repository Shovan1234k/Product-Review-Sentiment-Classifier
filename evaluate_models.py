"""
Script to evaluate models and create visualizations:
- Confusion matrices
- Word clouds for each sentiment class
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud
import joblib
import os
from collections import Counter
from preprocessing import TextPreprocessor

def load_data_and_models():
    """Load the dataset and trained models."""
    # Load data
    df = pd.read_csv('data/product_reviews.csv')
    
    # Load vectorizer
    vectorizer = joblib.load('models/vectorizer.pkl')
    
    # Load models
    models = {}
    model_files = {
        'Naive Bayes': 'models/naive_bayes.pkl',
        'Logistic Regression': 'models/logistic_regression.pkl',
        'SVM': 'models/svm.pkl'
    }
    
    for name, path in model_files.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    
    return df, vectorizer, models

def plot_confusion_matrices(df, vectorizer, models):
    """Create confusion matrices for all models."""
    print("Creating confusion matrices...")
    
    # Preprocess data
    preprocessor = TextPreprocessor()
    df['processed_text'] = preprocessor.preprocess_batch(df['review_text'])
    df = df[df['processed_text'].str.len() > 0]
    
    # Prepare test data (using same split as training)
    from sklearn.model_selection import train_test_split
    X = df['processed_text'].values
    y = df['sentiment'].values
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_test_vec = vectorizer.transform(X_test)
    
    # Create confusion matrices for each model
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (model_name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test_vec)
        
        # Get unique labels from both y_test and y_pred, sorted
        all_labels = sorted(set(list(y_test) + list(y_pred)))
        cm = confusion_matrix(y_test, y_pred, labels=all_labels)
        
        # Capitalize labels for display
        display_labels = [label.capitalize() for label in all_labels]
        
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=display_labels,
            yticklabels=display_labels,
            ax=axes[idx]
        )
        axes[idx].set_title(f'{model_name} Confusion Matrix')
        axes[idx].set_ylabel('True Label')
        axes[idx].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    os.makedirs('static', exist_ok=True)
    plt.savefig('static/confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("Confusion matrices saved to static/confusion_matrices.png")
    plt.close()

def create_wordclouds(df):
    """Create word clouds for each sentiment class."""
    print("Creating word clouds...")
    
    # Preprocess data
    preprocessor = TextPreprocessor()
    df['processed_text'] = preprocessor.preprocess_batch(df['review_text'])
    
    # Create word clouds for each sentiment
    sentiments = ['positive', 'negative', 'neutral']
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, sentiment in enumerate(sentiments):
        sentiment_texts = df[df['sentiment'] == sentiment]['processed_text'].tolist()
        all_text = ' '.join(sentiment_texts)
        
        if all_text:
            wordcloud = WordCloud(
                width=800, height=400,
                background_color='white',
                max_words=100,
                colormap='viridis' if sentiment == 'positive' else ('Reds' if sentiment == 'negative' else 'Greys')
            ).generate(all_text)
            
            axes[idx].imshow(wordcloud, interpolation='bilinear')
            axes[idx].axis('off')
            axes[idx].set_title(f'{sentiment.capitalize()} Reviews Word Cloud', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    os.makedirs('static', exist_ok=True)
    plt.savefig('static/wordclouds.png', dpi=300, bbox_inches='tight')
    print("Word clouds saved to static/wordclouds.png")
    plt.close()

def plot_model_comparison():
    """Create a bar chart comparing model performance."""
    print("Creating model comparison chart...")
    
    import json
    if not os.path.exists('models/results_summary.json'):
        print("Results summary not found. Please train models first.")
        return
    
    with open('models/results_summary.json', 'r') as f:
        results = json.load(f)
    
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    os.makedirs('static', exist_ok=True)
    plt.savefig('static/model_comparison.png', dpi=300, bbox_inches='tight')
    print("Model comparison chart saved to static/model_comparison.png")
    plt.close()

def main():
    """Main function to generate all visualizations."""
    print("Loading data and models...")
    df, vectorizer, models = load_data_and_models()
    
    if not models:
        print("No trained models found. Please run train_models.py first.")
        return
    
    # Create visualizations
    plot_confusion_matrices(df, vectorizer, models)
    create_wordclouds(df)
    plot_model_comparison()
    
    print("\nAll visualizations created successfully!")

if __name__ == "__main__":
    main()

