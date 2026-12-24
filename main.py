import joblib
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scalar", StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])
    return full_pipeline

choice = input("Choose an option:\n1. Train model\n2. Test model\nEnter option number: ")
if choice == "1":
    # 1. Load Data
    housing = pd.read_csv("data.csv")

    # 2. Clean Data
    housing = housing.drop_duplicates().reset_index(drop=True)
    housing = housing.drop(columns="Per_Sqft")

    # 3. Create stratified test set
    housing["Price_cat"] = pd.qcut(housing["Price"], q=5, labels=[1, 2, 3, 4, 5])
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing["Price_cat"]):
        housing.loc[test_index].drop("Price_cat", axis =1).to_csv("test.csv", index=False)
        housing = housing.loc[train_index].drop(columns="Price_cat")

    # 4. Separate features and labels
    housing_features = housing.drop(columns="Price")
    housing_labels = housing["Price"].copy()

    cat_attribs = ["Furnishing", "Locality", "Status", "Transaction", "Type"]
    num_attribs = housing_features.drop(cat_attribs, axis =1).columns.to_list()

    # 5. Transform data and train model
    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model is trained, congrats")

elif choice == "2":
    # Inference
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("test.csv")
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data["Predicted_Price"] = predictions
    input_data["Error"] = abs(input_data["Price"] - input_data["Predicted_Price"])

    input_data.to_csv("output.csv", index = False)
    print("Inference complete. Results saved to output.csv")
    
else:
    print("Invalid Option!")