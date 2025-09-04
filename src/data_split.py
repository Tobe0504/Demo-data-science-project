import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_FILE

print(PROCESSED_FILE, 'Check')

def load_data(path=PROCESSED_FILE):
    df = pd.read_csv(path)
    return df

def split_data(df, target_col="target_num", test_size=0.2, random_state=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    print("Train/Test shapes:", X_train.shape, X_test.shape)
