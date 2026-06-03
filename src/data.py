import os
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATA_PATH = os.path.join(DATA_DIR, "creditcard.csv")
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

def download_dataset():
    """Downloads the credit card fraud detection dataset if not already cached."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        print("This might take a moment as the file is around 150MB...")
        
        # Simple progress report wrapper
        def report(block_num, block_size, total_size):
            read_so_far = block_num * block_size
            if total_size > 0:
                percent = read_so_far * 1e2 / total_size
                if block_num % 1000 == 0 or percent >= 100:
                    print(f"Downloaded {percent:.1f}% ({read_so_far / (1024*1024):.1f} MB of {total_size / (1024*1024):.1f} MB)")
            else:
                if block_num % 1000 == 0:
                    print(f"Downloaded {read_so_far / (1024*1024):.1f} MB")
                    
        urllib.request.urlretrieve(DATASET_URL, DATA_PATH, reporthook=report)
        print("Download completed successfully!")
    else:
        print("Dataset already cached locally.")

def load_raw_data():
    """Loads the cached dataset as a Pandas DataFrame."""
    download_dataset()
    return pd.read_csv(DATA_PATH)

def preprocess_data(df):
    """
    Preprocesses the credit card dataset.
    Scales Time and Amount using RobustScaler (less sensitive to outliers).
    Returns X (features) and y (target class).
    """
    # Create a copy to avoid SettingWithCopyWarning
    processed_df = df.copy()
    
    # Scale Time and Amount
    scaler = RobustScaler()
    processed_df['scaled_amount'] = scaler.fit_transform(processed_df['Amount'].values.reshape(-1, 1))
    processed_df['scaled_time'] = scaler.fit_transform(processed_df['Time'].values.reshape(-1, 1))
    
    # Drop original columns
    processed_df.drop(['Time', 'Amount'], axis=1, inplace=True)
    
    # Move scaled columns to the front
    scaled_amount = processed_df.pop('scaled_amount')
    scaled_time = processed_df.pop('scaled_time')
    processed_df.insert(0, 'scaled_amount', scaled_amount)
    processed_df.insert(0, 'scaled_time', scaled_time)
    
    X = processed_df.drop('Class', axis=1)
    y = processed_df['Class']
    
    return X, y

def get_train_test_data(test_size=0.2, random_state=42):
    """
    Loads, preprocesses, and splits the data into train and test sets.
    """
    df = load_raw_data()
    X, y = preprocess_data(df)
    
    # Stratified split to maintain fraud ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

class TransactionSimulator:
    """
    Simulates a stream of credit card transactions.
    Injects normal and anomalous (fraudulent) transactions on demand.
    """
    def __init__(self, X_test, y_test):
        self.X_test = X_test
        self.y_test = y_test
        
        # Split into normal and fraudulent indices for custom stream injection
        self.normal_indices = np.where(y_test == 0)[0]
        self.fraud_indices = np.where(y_test == 1)[0]
        
        self.normal_ptr = 0
        self.fraud_ptr = 0
        
        # Shuffle indices
        np.random.shuffle(self.normal_indices)
        np.random.shuffle(self.fraud_indices)

    def get_next_transaction(self, fraud_probability=0.05):
        """
        Retrieves the next transaction.
        We can force a specific fraud_probability to simulate a realistic/adjustable stream.
        """
        # Determine whether to return a normal or fraud transaction
        is_fraud = np.random.random() < fraud_probability
        
        # If no fraud transactions left, default to normal, and vice versa
        if is_fraud and len(self.fraud_indices) > 0:
            idx = self.fraud_indices[self.fraud_ptr]
            self.fraud_ptr = (self.fraud_ptr + 1) % len(self.fraud_indices)
        else:
            idx = self.normal_indices[self.normal_ptr]
            self.normal_ptr = (self.normal_ptr + 1) % len(self.normal_indices)
            is_fraud = False
            
        row = self.X_test.iloc[idx]
        
        # Return features as dict, plus the true class
        transaction = row.to_dict()
        
        # Add human-friendly synthetic values for the dashboard
        # Let's map scaled_amount back to an estimation of the original amount for display
        # Default RobustScaler stats for Amount (median approx 22, IQR approx 77)
        original_amount = float(transaction['scaled_amount'] * 77.165 + 22.0)
        original_amount = max(0.01, round(original_amount, 2))
        
        # Add random card number and merchant info for realistic display
        merchants = ["Supermarket", "Gas Station", "Online Electronics", "Coffee Shop", 
                     "App Store", "Luxury Fashion", "Fast Food", "Ride Share", "Unknown Online Shop"]
        merchant = np.random.choice(merchants)
        if is_fraud:
            # Fraudulent transactions might have higher amounts or specific merchants
            if np.random.random() < 0.7:
                original_amount = round(np.random.uniform(500, 5000), 2)
                merchant = np.random.choice(["Luxury Fashion", "Online Electronics", "Unknown Online Shop"])
                
        card_types = ["Visa", "Mastercard", "Amex"]
        card = f"{np.random.choice(card_types)} **** {np.random.randint(1000, 9999)}"
        
        # Format the transaction object
        transaction_data = {
            "features": transaction,
            "display": {
                "amount": original_amount,
                "merchant": merchant,
                "card": card,
                "time_offset": int(transaction['scaled_time'] * 47000 + 86400) # estimated original seconds
            },
            "true_class": int(is_fraud)
        }
        
        return transaction_data
