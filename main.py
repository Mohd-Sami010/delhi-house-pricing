import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
    num_pipline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
    ])

    cat_pipline = Pipeline([ 
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipline, num_attribs), 
        ('cat', cat_pipline, cat_attribs)
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    df = pd.read_csv("data.csv")

    df["price_cat"] = pd.qcut(
    df["Price"],
    q=5,
    labels=False,
    duplicates="drop"
    )

    split = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(split.split(df, df["price_cat"]))

    train = df.loc[train_idx].drop(columns="price_cat")
    test = df.loc[test_idx].drop(columns="price_cat")

    test.to_csv("test.csv", index = False)
    test.drop(columns="Price").to_csv("input.csv", index = False)

    labels = train["Price"].copy()
    df = train.drop("Price", axis=1)

    num_attribs = df.drop(["Furnishing", "Locality", "Status", "Transaction", "Type"], axis=1).columns.tolist()
    cat_attribs = ["Furnishing", "Locality", "Status", "Transaction", "Type"]

    pipeline = build_pipeline(num_attribs, cat_attribs)
    df_prepared = pipeline.fit_transform(df)

    # model = LinearRegression()
    model = RandomForestRegressor(random_state=42)
    model.fit(df_prepared, labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model is Trained, Congrats!")

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data["Price"] = predictions

    input_data.to_csv("output.csv", index = False)
    print("Done!")