import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import joblib

# Load train dataset
train_url = "https://huggingface.co/datasets/bpatni1/MLOps/resolve/main/train.csv"
train_df = pd.read_csv(train_url)

# Option A final features
features = [
    "Age",
    "MonthlyIncome",
    "DurationOfPitch",
    "Passport",
    "NumberOfTrips",
    "PitchSatisfactionScore",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "CityTier",
    "ProductPitched",
]
target = "ProdTaken"

X = train_df[features]
y = train_df[target]

# Categorical and numeric separation
categorical = ["CityTier", "ProductPitched"]
numeric = [col for col in features if col not in categorical]

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric)
    ]
)

# Model
model = RandomForestClassifier(random_state=42)

# Hyperparameters
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None]
}

# Pipeline
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Grid search
grid = GridSearchCV(pipeline, param_grid, cv=3, scoring="accuracy", n_jobs=-1)
grid.fit(X, y)

print("Best Params:", grid.best_params_)

# Save best model
joblib.dump(grid.best_estimator_, "best_wellness_model.pkl")
print("Model saved.")
