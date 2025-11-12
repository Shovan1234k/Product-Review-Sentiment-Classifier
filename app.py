"""
Flask web application for Product Review Sentiment Classification.
"""

from flask import Flask, render_template, request, jsonify
import joblib
import os
from preprocessing import TextPreprocessor

app = Flask(__name__)

# Load models and vectorizer
MODEL_PATH = 'models/best_model.pkl'
VECTORIZER_PATH = 'models/vectorizer.pkl'

# Initialize preprocessor
preprocessor = TextPreprocessor()

# Simple keyword fallback lists for very short or out-of-vocabulary inputs
POSITIVE_KEYWORDS = {
    'nice', 'excellent', 'amazing', 'great', 'love', 'good', 'fantastic', 'wonderful',
    'recommend', 'perfect', 'best', 'satisfied', 'awesome'
}
NEGATIVE_KEYWORDS = {
    'terrible', 'awful', 'bad', 'poor', 'disappointed', 'waste', 'worst', 'defective',
    'broken', 'frustrated', 'hate', 'unsatisfied'
}

# Load model and vectorizer
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("Models loaded successfully!")
except FileNotFoundError as e:
    print(f"Error loading models: {e}")
    print("Please run train_models.py first to train the models.")
    model = None
    vectorizer = None

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict sentiment for a given review."""
    if model is None or vectorizer is None:
        return jsonify({
            'error': 'Models not loaded. Please train the models first.'
        }), 500
    
    try:
        # Get review text from request
        data = request.get_json()
        review_text = data.get('review', '')
        
        if not review_text:
            return jsonify({
                'error': 'Please provide a review text.'
            }), 400
        
        # Preprocess the review
        processed_text = preprocessor.preprocess(review_text)
        
        if not processed_text:
            return jsonify({
                'error': 'Could not process the review text. Please try again.'
            }), 400
        
        # Vectorize the text
        text_vector = vectorizer.transform([processed_text])

        # If the vector is empty (no known vocabulary tokens), use a small keyword fallback
        try:
            nonzero = text_vector.nnz  # number of non-zero elements in sparse matrix
        except Exception:
            nonzero = 0

        if nonzero == 0:
            # Check tokens against simple keyword lists
            tokens = set(processed_text.split())
            pos_found = any(tok in POSITIVE_KEYWORDS for tok in tokens)
            neg_found = any(tok in NEGATIVE_KEYWORDS for tok in tokens)

            if pos_found and not neg_found:
                prob_dict = {'positive': 0.7, 'neutral': 0.2, 'negative': 0.1}
                return jsonify({'sentiment': 'positive', 'confidence': prob_dict['positive'], 'probabilities': prob_dict})
            elif neg_found and not pos_found:
                prob_dict = {'positive': 0.1, 'neutral': 0.2, 'negative': 0.7}
                return jsonify({'sentiment': 'negative', 'confidence': prob_dict['negative'], 'probabilities': prob_dict})
            else:
                # Fallback to neutral when nothing is recognized
                prob = 1.0 / 3.0
                prob_dict = {'positive': prob, 'neutral': prob, 'negative': prob}
                return jsonify({'sentiment': 'neutral', 'confidence': prob, 'probabilities': prob_dict})
        
        # Predict sentiment
        prediction = model.predict(text_vector)[0]
        
        # Get prediction probabilities
        probabilities = model.predict_proba(text_vector)[0]
        classes = model.classes_

        # Create probability dictionary
        prob_dict = {
            class_name: float(prob) 
            for class_name, prob in zip(classes, probabilities)
        }

        # Decide final sentiment. If top probabilities are tied, prefer 'neutral' when available.
        sorted_probs = sorted(list(probabilities), reverse=True)
        top = sorted_probs[0]
        second = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        eps = 1e-8
        if abs(top - second) < eps and 'neutral' in classes:
            sentiment_label = 'neutral'
        else:
            sentiment_label = classes[list(probabilities).index(top)]

        confidence = float(prob_dict.get(sentiment_label, top))

        return jsonify({
            'sentiment': sentiment_label,
            'confidence': confidence,
            'probabilities': prob_dict
        })
    
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None
    })

if __name__ == '__main__':
    # Disable the reloader to avoid repeated imports and unstable restarts during debugging
    app.run(host='0.0.0.0', port=5000, debug=False)

