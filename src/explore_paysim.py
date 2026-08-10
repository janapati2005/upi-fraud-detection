import pandas as pd

df = pd.read_csv("data/raw/PS_20174392719_1491204439457_log.csv")

print("Shape:", df.shape)
print("\nColumns:", list(df.columns))
print("\nData types:\n", df.dtypes)
print("\nFirst 5 rows:\n", df.head())
print("\nFraud count:\n", df["isFraud"].value_counts())
print("\nFraud rate: {:.4f}%".format(df["isFraud"].mean() * 100))
print("\nTransaction types:\n", df["type"].value_counts())
# How often does the same account appear as both sender and receiver across different transactions?
sender_counts = df["nameOrig"].value_counts()
receiver_counts = df["nameDest"].value_counts()

print("\nTop 5 most frequent senders:\n", sender_counts.head())
print("\nTop 5 most frequent receivers:\n", receiver_counts.head())
print("\nAccounts appearing as sender more than once:", (sender_counts > 1).sum())
print("Accounts appearing as receiver more than once:", (receiver_counts > 1).sum())