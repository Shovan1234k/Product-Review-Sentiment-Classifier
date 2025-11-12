"""
Text preprocessing module for product reviews.
Handles lowercase conversion, punctuation removal, stopwords removal, and lemmatization.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

class TextPreprocessor:
    """Class for preprocessing text data."""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        # Add custom stopwords if needed
        self.stop_words.update(['product', 'item', 'purchase', 'buy', 'bought'])
    
    def preprocess(self, text):
        """
        Preprocess a single text string.
        
        Args:
            text (str): Input text to preprocess
            
        Returns:
            str: Preprocessed text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and special characters (keep alphanumeric and spaces)
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        
        # Join tokens back into a string
        return ' '.join(processed_tokens)
    
    def preprocess_batch(self, texts):
        """
        Preprocess a list of texts.
        
        Args:
            texts (list): List of text strings to preprocess
            
        Returns:
            list: List of preprocessed text strings
        """
        return [self.preprocess(text) for text in texts]

