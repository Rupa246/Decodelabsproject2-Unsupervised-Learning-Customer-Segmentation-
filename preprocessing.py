import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_clean_data(filepath):
    """Loads dataset, removes duplicates, and fills missing values."""
    df = pd.read_csv(filepath)
    
    # Drop duplicates
    df.drop_duplicates(inplace=True)
    
    # Fill missing values with column means
    df.fillna(df.mean(numeric_only=True), inplace=True)
    return df

def preprocess_features(df, id_column="CustomerID"):
    """Drops ID columns, encodes categorical variables, and scales features."""
    # Drop identifiers that don't help with clustering
    X = df.drop(id_column, axis=1)
    
    # One-hot encode categorical features (e.g., Gender)
    X = pd.get_dummies(X, drop_first=True)
    
    # Scale features using standard normal distribution
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, scaler