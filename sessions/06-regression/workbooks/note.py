from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

# Step 1: fill in missing values
imputer = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", SimpleImputer(strategy="most_frequent"), cat_cols),
    ],
    verbose_feature_names_out=False,
)

# Step 2: scale numbers, one-hot encode categories
encoder = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ],
    verbose_feature_names_out=False,
)

model = Pipeline(steps=[
    ("impute", imputer),
    ("encode", encoder),
    ("lr", LogisticRegression(max_iter=1000)),
]).set_output(transform="pandas")

model.fit(X_train, y_train)
print(model.score(X_test, y_test))