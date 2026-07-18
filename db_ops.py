import pandas as pd
import os

CSV_FILE_PATH = os.path.join(os.path.dirname(__file__), 'data', 'expenses.csv')

def init_db():
    if not os.path.exists(os.path.dirname(CSV_FILE_PATH)):
        os.makedirs(os.path.dirname(CSV_FILE_PATH), exist_ok=True)
        
    needs_init = False
    if not os.path.exists(CSV_FILE_PATH):
        needs_init = True
    else:
        try:
            df = pd.read_csv(CSV_FILE_PATH)
            if len(df) <= 1:
                needs_init = True
        except:
            needs_init = True

    if needs_init:
        mock_data = {
            'Date': ['2026-07-01', '2026-07-05', '2026-07-10', '2026-07-14', '2026-07-18', '2026-07-19'],
            'Description': [
                'Monthly Wifi Bill', 
                'Swiggy Food Order', 
                'Uber Ride to College', 
                'Netflix Subscription', 
                'Data Science Textbook',
                'Birthday celebration'
            ],
            'Amount': [799, 350, 180, 199, 620, 500],
            'Category': ['Utilities', 'Food', 'Travel', 'Entertainment', 'Education', 'Food']
        }
        df = pd.DataFrame(mock_data)
        df.to_csv(CSV_FILE_PATH, index=False)

def load_expenses() -> pd.DataFrame:
    """Fetch all expenses. Easily swapped for cloud DB."""
    if not os.path.exists(CSV_FILE_PATH):
        init_db()
    return pd.read_csv(CSV_FILE_PATH)

def save_expense(date, description, amount, category):
    """Save an expense. Easily swapped for cloud DB."""
    new_data = pd.DataFrame({
        'Date': [date],
        'Description': [description],
        'Amount': [amount],
        'Category': [category]
    })
    new_data.to_csv(CSV_FILE_PATH, mode='a', header=not os.path.exists(CSV_FILE_PATH), index=False)

def delete_expenses(indices_to_drop):
    df = load_expenses()
    df = df.drop(indices_to_drop, errors='ignore')
    df.to_csv(CSV_FILE_PATH, index=False)

def factory_reset():
    if os.path.exists(CSV_FILE_PATH):
        os.remove(CSV_FILE_PATH)
    init_db()
