import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

data = {
    'Description': [
        'Uber ride to airport', 'Lyft', 'Subway ticket', 'Train to boston', 'Gas station',
        'Burger King', 'McDonalds', 'Lunch at Sweetgreen', 'Dinner with friends', 'Coffee shop',
        'Netflix subscription', 'Spotify premium', 'Movie theater', 'Concert tickets',
        'Electric bill', 'Water bill', 'Internet Comcast', 'Rent payment',
        'Whole Foods', 'Trader Joes', 'Walmart groceries',
        'Amazon purchase', 'New shoes', 'Clothing store', 'Apple store',
        'Doctor visit', 'Pharmacy', 'Gym membership', 'Aspirin'
    ],
    'Category': [
        'Travel', 'Travel', 'Travel', 'Travel', 'Travel',
        'Food', 'Food', 'Food', 'Food', 'Food',
        'Entertainment', 'Entertainment', 'Entertainment', 'Entertainment',
        'Utilities', 'Utilities', 'Utilities', 'Utilities',
        'Groceries', 'Groceries', 'Groceries',
        'Shopping', 'Shopping', 'Shopping', 'Shopping',
        'Health', 'Health', 'Health', 'Health'
    ]
}

df = pd.DataFrame(data)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words='english'), MultinomialNB())

print("Training the ML categorization model...")
model.fit(df['Description'], df['Category'])
print("Training complete.")

model_path = os.path.join(MODEL_DIR, 'expense_model.pkl')
joblib.dump(model, model_path)
print(f"Model successfully saved to {model_path}")
