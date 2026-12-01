"""Train the classification and regression models listed in the SC5313 lab plan.

This script does not run on import. Run it explicitly with:
    python train_models.py --data fire_archive_J1V-C2_790572.csv

Generated files are written only to the output/ directory.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Keep the same random seed so the split and results can be repeated.
RANDOM_STATE = 42
TARGET_CLASSIFICATION = "type"
TARGET_REGRESSION = "frp"
MINORITY_CLASS = 3


# Read the CSV file path and output folder from the command line.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SC5313 lab-plan models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("fire_archive_J1V-C2_790572.csv"),
        help="Path to the fire archive CSV (default: ./fire_archive_J1V-C2_790572.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for generated metrics and trained models (default: ./output).",
    )
    return parser.parse_args()


# Prepare date and time columns as useful numeric features.
# Also remove columns that have the same value in every row.
def engineer_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create numeric date/time features and remove constant predictors."""
    data = frame.copy()

    if "acq_date" in data.columns:
        dates = pd.to_datetime(data.pop("acq_date"), errors="coerce")
        day_of_year = dates.dt.dayofyear.astype(float)
        data["acq_month"] = dates.dt.month
        data["acq_weekday"] = dates.dt.dayofweek
        data["acq_dayofyear_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
        data["acq_dayofyear_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    if "acq_time" in data.columns:
        raw_time = pd.to_numeric(data.pop("acq_time"), errors="coerce")
        hour = np.floor(raw_time / 100)
        minute = raw_time % 100
        minute_of_day = (hour * 60 + minute).where(
            hour.between(0, 23) & minute.between(0, 59)
        )
        data["acq_time_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
        data["acq_time_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)

    constant_columns = [
        column for column in data.columns if data[column].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        data = data.drop(columns=constant_columns)

    return data, constant_columns


# Prepare numeric and text columns separately.
# Numeric values are filled and scaled; text values are filled and one-hot encoded.
def make_preprocessor(features: pd.DataFrame, *, multinomial: bool = False) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    numeric_steps.append(
        ("scaler", MinMaxScaler() if multinomial else StandardScaler())
    )
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(transformers=transformers, remainder="drop")


# Join preprocessing and the chosen algorithm into one safe pipeline.
# This makes sure preprocessing is learned from training data only.
def make_pipeline(features: pd.DataFrame, estimator, *, multinomial: bool = False) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(features, multinomial=multinomial)),
            ("model", estimator),
        ]
    )


# Some algorithms, especially SVM and KNN, can take a long time.
# Use a random, class-balanced subset for those algorithms to keep the run practical.
def limit_training_rows(
    features: pd.DataFrame,
    target: pd.Series,
    max_rows: int | None,
    *,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Use a stratified subset for algorithms with high computational cost."""
    if max_rows is None or len(features) <= max_rows:
        return features, target

    subset_x, _, subset_y, _ = train_test_split(
        features,
        target,
        train_size=max_rows,
        random_state=RANDOM_STATE,
        stratify=target if stratify and target.nunique() > 1 else None,
    )
    return subset_x, subset_y


# List every classification algorithm required by the lab plan.
# Each entry includes its settings and a small set of settings to compare during tuning.
def classification_specs() -> dict:
    """All classification algorithms named in the supplied SC5313 lab plan."""
    return {
        # KNN: use the nearest examples to predict the class.
        "KNN": {
            "estimator": KNeighborsClassifier(
                n_neighbors=7, weights="distance", metric="euclidean", n_jobs=-1
            ),
            "max_rows": 10000,
            "grid": {
                "model__n_neighbors": [5, 7, 11],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"],
            },
        },
        # Logistic Regression: use a weighted linear model to separate classes.
        "Logistic Regression": {
            "estimator": LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            "max_rows": None,
            "grid": {"model__C": [0.1, 1.0, 10.0]},
        },
        # Linear SVM: find a straight boundary between classes.
        "SVM - Linear Kernel": {
            "estimator": SVC(kernel="linear", C=1.0, class_weight="balanced"),
            "max_rows": 8000,
            "grid": {"model__C": [0.5, 1.0, 2.0]},
        },
        # Polynomial SVM: allow a curved boundary between classes.
        "SVM - Polynomial Kernel": {
            "estimator": SVC(
                kernel="poly", degree=3, C=1.0, gamma="scale", class_weight="balanced"
            ),
            "max_rows": 8000,
            "grid": {
                "model__C": [0.5, 1.0],
                "model__degree": [2, 3],
            },
        },
        # RBF SVM: learn a flexible non-linear boundary.
        "SVM - RBF Kernel": {
            "estimator": SVC(
                kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"
            ),
            "max_rows": 8000,
            "grid": {
                "model__C": [0.5, 1.0, 2.0],
                "model__gamma": ["scale", 0.01],
            },
        },
        # Gaussian Naive Bayes: model numeric values with a normal distribution.
        "Gaussian Naive Bayes": {
            "estimator": GaussianNB(),
            "max_rows": None,
            "grid": {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
            "balanced_nb_weights": True,
        },
        # Multinomial Naive Bayes: use non-negative scaled features.
        "Multinomial Naive Bayes": {
            "estimator": MultinomialNB(alpha=1.0, fit_prior=False),
            "max_rows": None,
            "grid": {"model__alpha": [0.5, 1.0, 2.0]},
            "multinomial": True,
            "balanced_nb_weights": True,
        },
        # Decision Tree: learn simple feature rules for each class.
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "max_rows": None,
            "grid": {
                "model__max_depth": [8, 16, None],
                "model__min_samples_leaf": [1, 2, 5],
            },
        },
        # Random Forest: combine many decision trees for a stable result.
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "max_rows": None,
            "grid": {
                "model__n_estimators": [150, 250],
                "model__max_depth": [None, 16],
            },
        },
        # Bagging: train trees on different data samples and combine their votes.
        "Bagging Classifier": {
            "estimator": BaggingClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=8, class_weight="balanced", random_state=RANDOM_STATE
                ),
                n_estimators=75,
                max_samples=0.8,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "max_rows": None,
            "grid": {"model__n_estimators": [50, 100]},
        },
        # AdaBoost: add small trees that focus more on previous mistakes.
        "AdaBoost": {
            "estimator": AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                n_estimators=100,
                learning_rate=0.5,
                random_state=RANDOM_STATE,
            ),
            "max_rows": None,
            "grid": {
                "model__n_estimators": [75, 125],
                "model__learning_rate": [0.3, 0.7],
            },
        },
    }


# Calculate several scores because the target classes are not equally common.
# Macro F1 gives each class equal importance; class 3 recall checks the rare class.
def classification_scores(actual: pd.Series, predicted: np.ndarray) -> dict:
    report = classification_report(
        actual, predicted, output_dict=True, zero_division=0
    )
    minority_key = str(MINORITY_CLASS)
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision_macro": precision_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(actual, predicted, average="macro", zero_division=0),
        "f1_macro": f1_score(actual, predicted, average="macro", zero_division=0),
        "f1_weighted": f1_score(actual, predicted, average="weighted", zero_division=0),
        "class_3_recall": report.get(minority_key, {}).get("recall", 0.0),
    }


# Give Naive Bayes balanced sample weights so the rare class is not ignored.
# Other algorithms use their own class_weight setting where available.
def fit_classifier(pipe: Pipeline, features: pd.DataFrame, target: pd.Series, spec: dict) -> Pipeline:
    fit_parameters = {}
    if spec.get("balanced_nb_weights"):
        counts = target.value_counts()
        sample_weights = target.map(
            {label: len(target) / (len(counts) * count) for label, count in counts.items()}
        ).to_numpy()
        fit_parameters["model__sample_weight"] = sample_weights
    pipe.fit(features, target, **fit_parameters)
    return pipe


# Tune the selected classifier using training data only.
# Cross-validation compares settings using Macro F1, not the final test set.
def tune_classifier(
    name: str,
    spec: dict,
    features: pd.DataFrame,
    target: pd.Series,
) -> Pipeline:
    search_x, search_y = limit_training_rows(
        features, target, spec["max_rows"], stratify=True
    )
    base_pipeline = make_pipeline(
        search_x,
        clone(spec["estimator"]),
        multinomial=spec.get("multinomial", False),
    )
    search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=spec["grid"],
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )

    fit_parameters = {}
    if spec.get("balanced_nb_weights"):
        counts = search_y.value_counts()
        sample_weights = search_y.map(
            {label: len(search_y) / (len(counts) * count) for label, count in counts.items()}
        ).to_numpy()
        fit_parameters["model__sample_weight"] = sample_weights

    search.fit(search_x, search_y, **fit_parameters)
    print(f"Tuned {name}: {search.best_params_}")

    final_x, final_y = limit_training_rows(
        features, target, spec["max_rows"], stratify=True
    )
    final_model = clone(search.best_estimator_)
    fit_classifier(final_model, final_x, final_y, spec)
    return final_model


# CLASSIFICATION WORKFLOW
# Predict the category in the 'type' column.
def run_classification(data: pd.DataFrame, output_dir: Path) -> None:
    if TARGET_CLASSIFICATION not in data.columns:
        raise ValueError(f"Required classification target '{TARGET_CLASSIFICATION}' is missing.")

    y = data[TARGET_CLASSIFICATION].astype(int)
    original_x = data.drop(columns=[TARGET_CLASSIFICATION, TARGET_REGRESSION], errors="ignore")
    x, constant_columns = engineer_features(original_x)

    # Keep a separate test set for the final evaluation.
    # Stratify keeps the rare class represented in each split.
    x_train_valid, x_test, y_train_valid, y_test = train_test_split(
        x,
        y,
        test_size=0.15,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    validation_fraction = 0.15 / 0.85
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train_valid,
        y_train_valid,
        test_size=validation_fraction,
        stratify=y_train_valid,
        random_state=RANDOM_STATE,
    )

    # Train and compare every classification algorithm on the validation set.
    specs = classification_specs()
    validation_rows = []
    for name, spec in specs.items():
        try:
            fit_x, fit_y = limit_training_rows(
                x_train, y_train, spec["max_rows"], stratify=True
            )
            model = make_pipeline(
                fit_x,
                clone(spec["estimator"]),
                multinomial=spec.get("multinomial", False),
            )
            fit_classifier(model, fit_x, fit_y, spec)
            predicted = model.predict(x_valid)
            validation_rows.append({"model": name, **classification_scores(y_valid, predicted)})
            print(f"Completed validation: {name}")
        except Exception as error:
            warnings.warn(f"Skipping {name}: {error}")

    if not validation_rows:
        raise RuntimeError("No classification model completed successfully.")

    # Save the comparison so it can be shown in the project output screenshots.
    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["f1_macro", "class_3_recall", "f1_weighted"],
        ascending=False,
    )
    validation_results.to_csv(output_dir / "classification_validation_results.csv", index=False)

    # Select the classifier with the highest validation Macro F1, then tune it.
    best_name = validation_results.iloc[0]["model"]
    print(f"Selected classifier using validation Macro F1: {best_name}")
    best_spec = specs[best_name]
    best_model = tune_classifier(best_name, best_spec, x_train, y_train)

    # Refit on train + validation; the test partition remains untouched until this point.
    final_fit_x, final_fit_y = limit_training_rows(
        x_train_valid, y_train_valid, best_spec["max_rows"], stratify=True
    )
    best_model = clone(best_model)
    fit_classifier(best_model, final_fit_x, final_fit_y, best_spec)

    # Test the chosen model once on data that was not used for selection or tuning.
    test_predictions = best_model.predict(x_test)
    test_scores = classification_scores(y_test, test_predictions)
    pd.DataFrame([{"selected_model": best_name, **test_scores}]).to_csv(
        output_dir / "classification_test_metrics.csv", index=False
    )

    report = classification_report(
        y_test, test_predictions, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        output_dir / "classification_test_classification_report.csv"
    )

    # Save a confusion matrix to show correct and incorrect class predictions.
    labels = sorted(y.unique().tolist())
    matrix = confusion_matrix(y_test, test_predictions, labels=labels)
    pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels],
    ).to_csv(output_dir / "classification_test_confusion_matrix.csv")

    pd.DataFrame(
        {"actual_type": y_test.to_numpy(), "predicted_type": test_predictions}
    ).to_csv(output_dir / "classification_test_predictions.csv", index=False)
    joblib.dump(best_model, output_dir / "best_classifier.joblib")

    if constant_columns:
        pd.Series(constant_columns, name="removed_constant_feature").to_csv(
            output_dir / "removed_constant_features.csv", index=False
        )

    print("Classification results saved in:", output_dir.resolve())


# List the regression algorithms from the lab plan.
# Regression predicts a number, so we use 'frp' as its target.
def regression_specs() -> dict:
    """Regression algorithms explicitly covered by the lab plan."""
    return {
        # Linear Regression: predict FRP with a linear relationship.
        "Linear Regression": {
            "estimator": LinearRegression(),
            "max_rows": None,
            "grid": {"model__fit_intercept": [True, False]},
        },
        # KNN Regression: predict FRP using nearby observations.
        "KNN Regression": {
            "estimator": KNeighborsRegressor(
                n_neighbors=7, weights="distance", metric="euclidean", n_jobs=-1
            ),
            "max_rows": 20000,
            "grid": {
                "model__n_neighbors": [5, 7, 11],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"],
            },
        },
        # Decision Tree Regression: predict FRP using learned feature rules.
        "Decision Tree Regression": {
            "estimator": DecisionTreeRegressor(
                max_depth=12, min_samples_leaf=2, random_state=RANDOM_STATE
            ),
            "max_rows": None,
            "grid": {
                "model__max_depth": [8, 16, None],
                "model__min_samples_leaf": [1, 2, 5],
            },
        },
    }


# Regression scores measure the size of prediction errors.
# Lower MAE/RMSE is better; R2 closer to 1 is better.
def regression_scores(actual: pd.Series, predicted: np.ndarray) -> dict:
    mse = mean_squared_error(actual, predicted)
    return {
        "mae": mean_absolute_error(actual, predicted),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(actual, predicted),
    }


# REGRESSION WORKFLOW
# Predict the numerical 'frp' value. This is a separate task from classification.
def run_regression(data: pd.DataFrame, output_dir: Path) -> None:
    if TARGET_REGRESSION not in data.columns:
        warnings.warn(
            f"Regression experiment skipped: numeric target '{TARGET_REGRESSION}' is missing."
        )
        return

    y = pd.to_numeric(data[TARGET_REGRESSION], errors="coerce")
    original_x = data.drop(columns=[TARGET_REGRESSION, TARGET_CLASSIFICATION], errors="ignore")
    x, _ = engineer_features(original_x)
    valid_rows = y.notna()
    x, y = x.loc[valid_rows], y.loc[valid_rows]

    x_train_valid, x_test, y_train_valid, y_test = train_test_split(
        x, y, test_size=0.15, random_state=RANDOM_STATE
    )
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train_valid,
        y_train_valid,
        test_size=0.15 / 0.85,
        random_state=RANDOM_STATE,
    )

    # Compare each regression algorithm on validation data.
    specs = regression_specs()
    validation_rows = []
    for name, spec in specs.items():
        fit_x, fit_y = limit_training_rows(x_train, y_train, spec["max_rows"])
        model = make_pipeline(fit_x, clone(spec["estimator"]))
        model.fit(fit_x, fit_y)
        predicted = model.predict(x_valid)
        validation_rows.append({"model": name, **regression_scores(y_valid, predicted)})
        print(f"Completed validation: {name}")

    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["rmse", "mae"], ascending=True
    )
    validation_results.to_csv(output_dir / "regression_validation_results.csv", index=False)

    best_name = validation_results.iloc[0]["model"]
    best_spec = specs[best_name]
    search_x, search_y = limit_training_rows(x_train, y_train, best_spec["max_rows"])
    search_pipeline = make_pipeline(search_x, clone(best_spec["estimator"]))
    search = GridSearchCV(
        estimator=search_pipeline,
        param_grid=best_spec["grid"],
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(search_x, search_y)

    final_x, final_y = limit_training_rows(
        x_train_valid, y_train_valid, best_spec["max_rows"]
    )
    best_model = clone(search.best_estimator_)
    best_model.fit(final_x, final_y)

    test_predictions = best_model.predict(x_test)
    pd.DataFrame([{"selected_model": best_name, **regression_scores(y_test, test_predictions)}]).to_csv(
        output_dir / "regression_test_metrics.csv", index=False
    )
    pd.DataFrame(
        {"actual_frp": y_test.to_numpy(), "predicted_frp": test_predictions}
    ).to_csv(output_dir / "regression_test_predictions.csv", index=False)
    joblib.dump(best_model, output_dir / "best_regressor.joblib")

    print(f"Selected regressor: {best_name}; tuned parameters: {search.best_params_}")
    print("Regression results saved in:", output_dir.resolve())


# MAIN PROGRAM
# Load the dataset, then run classification and regression.
# This script only creates output files when you run it yourself.
def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {args.data}. Put the CSV in the project root or pass --data."
        )

    # Create the output folder only when the script is actually run.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data)

    print(f"Loaded dataset: {data.shape[0]:,} rows x {data.shape[1]} columns")
    print("Target classes:", data[TARGET_CLASSIFICATION].value_counts().sort_index().to_dict())
    print("Models are being evaluated; generated files will be written to output/.")

    # Run both project tasks and save their results in output/.
    run_classification(data, args.output_dir)
    run_regression(data, args.output_dir)
    print("All requested experiments completed.")


if __name__ == "__main__":
    main()
