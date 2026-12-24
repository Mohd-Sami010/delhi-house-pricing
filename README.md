# Delhi House Price Prediction

A machine learning regression project that predicts residential property prices in Delhi using property characteristics such as area, BHK, bathrooms, furnishing, locality and property type.

## Project Overview

The goal of this project is to explore real estate data and build a machine learning model capable of estimating property prices based on historical listings.

This project covers the complete machine learning workflow, from exploratory data analysis and data preprocessing to model training, evaluation and prediction on unseen data.

## Dataset

- **Dataset:** Delhi House Price Dataset
- **Initial records:** 1,259
- **Records after duplicate removal:** 1,176
- **Training records:** 940
- **Testing records:** 236
- **Target variable:** `Price`

### Features

| Feature | Description |
|---|---|
| Area | Property area |
| BHK | Number of bedrooms, halls and kitchens |
| Bathroom | Number of bathrooms |
| Furnishing | Furnishing status |
| Locality | Property location |
| Parking | Number of parking spaces |
| Status | Property construction status |
| Transaction | Transaction type |
| Type | Property type |

`Per_Sqft` was excluded because it is derived from price and area and could introduce target leakage.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Workflow

### 1. Exploratory Data Analysis

- Inspected dataset structure, data types and statistical summaries.
- Identified missing values and duplicate records.
- Explored relationships between property prices and numerical features.
- Visualized distributions and feature relationships.

### 2. Data Preprocessing

- Removed duplicate records.
- Excluded the `Per_Sqft` feature to prevent target leakage.
- Created an 80/20 stratified train-test split using price categories.
- Handled missing numerical values using median imputation.
- Handled missing categorical values using most-frequent imputation.
- Scaled numerical features using `StandardScaler`.
- Encoded categorical features using `OneHotEncoder`.

Preprocessing was implemented using Scikit-learn's `Pipeline` and `ColumnTransformer`.

### 3. Model Development

Experimented with three regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Random Forest was selected for the final prediction model based on the initial model comparison.

### 4. Model Evaluation

The final Random Forest model was evaluated on a held-out test dataset containing 236 property listings.

| Metric | Result |
|---|---:|
| R² Score | 0.789 |
| Mean Absolute Error (MAE) | ₹62.26 lakh |
| Root Mean Squared Error (RMSE) | ₹1.30 crore |
| Mean Absolute Percentage Error (MAPE) | 34.85% |

These results indicate that the model captures useful patterns in the dataset, although prediction errors remain significant, particularly for some high-priced properties.

### 5. Model Persistence and Prediction

- Saved the trained model using Joblib.
- Saved the preprocessing pipeline separately.
- Loaded the saved artifacts for inference.
- Generated predictions for unseen property records.
- Exported predictions and absolute errors to a CSV file.

## Project Structure

```text
Delhi-House-Price-Prediction/
│
├── data.csv
├── test.csv
├── output.csv
│
├── notebooks/
│   └── delhi_house_price.ipynb
│
├── main.py
├── model.pkl
├── pipeline.pkl
│
├── requirements.txt
└── README.md
```

## Running the Project

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Delhi-House-Price-Prediction
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib joblib jupyter
```

### 3. Prepare the dataset

Place the dataset in the project root directory as `data.csv`.

Dataset source: [Add the original Kaggle dataset URL here.]

### 4. Run the project

```bash
python main.py
```

When prompted, choose one of the available options:

```text
Choose an option:
1. Train model
2. Test model
Enter option number:
```

- Enter `1` to train the Random Forest model. The script creates `test.csv`, then saves the trained model and preprocessing pipeline as `model.pkl` and `pipeline.pkl`.
- Enter `2` to test the saved model. The script requires `model.pkl`, `pipeline.pkl`, and `test.csv`; it loads `test.csv`, generates predictions, and saves `output.csv` with `Predicted_Price` and `Error` columns.

Run training with option `1` at least once before running testing with option `2`.

## Limitations and Future Improvements

- The dataset is relatively small for a real estate prediction problem.
- Unusual property listings and extreme prices can cause large prediction errors.
- Further hyperparameter optimization could improve model performance.
- More recent and diverse property listings could improve generalization.
- A user-friendly interface could make predictions accessible without requiring CSV input.
- A locality-based price comparison feature could help identify potentially overpriced or underpriced listings.

## Disclaimer

This project is an educational machine learning experiment. Predictions are estimates based on the available dataset and should not be treated as professional property valuations or financial advice.