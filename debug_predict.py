from preprocessing import TextPreprocessor
import joblib
import os

MODEL_PATH = 'models/best_model.pkl'
VECTORIZER_PATH = 'models/vectorizer.pkl'

preprocessor = TextPreprocessor()

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    print('Model or vectorizer not found. Run train_models.py first.')
    exit(1)

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print('Model classes:', model.classes_)

samples = [
    "This product is amazing, I love it!",
    "Terrible product, broke after one use.",
    "It's okay, does the job.",
    "Excellent quality, highly recommend!",
    "Not worth the money, very disappointed"
]

for s in samples:
    processed = preprocessor.preprocess(s)
    vec = vectorizer.transform([processed])
    pred = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    prob_dict = {c: float(p) for c, p in zip(model.classes_, probs)}
    print('\nINPUT:', s)
    print('Processed:', processed)
    print('Prediction:', pred)
    print('Probabilities:', prob_dict)
