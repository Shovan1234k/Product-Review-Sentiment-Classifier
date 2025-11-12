"""
Setup script to initialize the project.
Downloads NLTK data and prepares the environment.
"""

import nltk
import os

def download_nltk_data():
    """Download required NLTK data."""
    print("Downloading NLTK data...")
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        print("✓ NLTK data downloaded successfully")
        return True
    except Exception as e:
        print(f"✗ Error downloading NLTK data: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    print("Creating directories...")
    directories = ['data', 'models', 'static', 'templates']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created {directory}/ directory")

def main():
    """Main setup function."""
    print("=" * 50)
    print("Product Review Sentiment Classifier - Setup")
    print("=" * 50)
    print()
    
    create_directories()
    print()
    download_nltk_data()
    print()
    print("=" * 50)
    print("Setup completed!")
    print("=" * 50)
    print()
    print("Next steps:")
    print("1. Run: python download_dataset.py")
    print("2. Run: python train_models.py")
    print("3. Run: python evaluate_models.py (optional)")
    print("4. Run: python app.py")
    print()

if __name__ == "__main__":
    main()

