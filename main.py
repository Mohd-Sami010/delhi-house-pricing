import pandas as pd

df = pd.read_csv("raw_data\\data.csv")

df["Per_Sqft"] = df["Per_Sqft"].fillna(df["Price"] / df["Area"])
# df["Parking"] = df["Parking"].fillna(df["Parking"].mean())
df["Bathroom"] = df["Bathroom"].fillna(df["Bathroom"].mean())
# df["Furnishing"] = df["Furnishing"].fillna("Unknown")
# df["Type"] = df["Type"].fillna("Unknown")

print(df.isnull().sum())

null_furnishing = df[df["Furnishing"].isna()]
print(null_furnishing)
# print(df[df["Furnishing"].isna()])
# print(df[df["Type"].isna()])