"""Compare 20 regression models on Kaggle House Prices data.

Expected input: data/train.csv from Kaggle's House Prices - Advanced Regression Techniques.
Run from this project's folder after installing requirements.txt.
"""
from __future__ import annotations

import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
OUT_DIR = ROOT / "outputs"
RANDOM_STATE = 42
TARGET = "SalePrice"

ARCHITECTURES = {
    "Linear Regression": "Fits a linear weighted sum of the input features by minimizing squared errors.",
    "Ridge Regression": "Linear regression with L2 regularization, which shrinks large coefficients.",
    "Lasso Regression": "Linear regression with L1 regularization, which can shrink some coefficients to zero.",
    "Elastic Net": "Linear model combining L1 and L2 regularization.",
    "Bayesian Ridge": "Linear regression with Bayesian priors on coefficient values and estimated noise precision.",
    "Huber Regression": "Robust linear regression using squared loss for small errors and a less-sensitive loss for large errors.",
    "K-Nearest Neighbours": "Predicts from nearby training examples, averaging neighbours with optional distance weighting.",
    "Support Vector Regression": "Fits a function within an error margin; the RBF kernel can model nonlinear patterns.",
    "Decision Tree": "Recursively splits feature space into regions and predicts a value within each leaf.",
    "Random Forest": "Averages many decision trees trained on bootstrapped samples and random feature subsets.",
    "Extra Trees": "A tree ensemble that adds more randomness to split selection to reduce variance.",
    "Gradient Boosting": "Builds shallow trees sequentially, each correcting residual patterns left by earlier trees.",
    "HistGradientBoosting": "Gradient-boosted trees that use histogram-binned feature values for efficient splits.",
    "AdaBoost": "Combines weak learners sequentially, increasing emphasis on examples that earlier learners fit poorly.",
    "Bagging Regressor": "Fits multiple base estimators on resampled training subsets and averages their predictions.",
    "MLP Neural Network": "A feed-forward multilayer perceptron with hidden layers, nonlinear activations, and learned weights.",
    "Partial Least Squares": "Projects correlated features into a smaller set of components chosen to explain feature-target relationships.",
    "XGBoost": "An optimized gradient-boosted decision-tree system with regularization and efficient tree construction.",
    "LightGBM": "A gradient-boosted tree framework that grows trees leaf-wise and uses histogram-based split finding.",
    "Kernel Ridge Regression": "Combines ridge-style regularisation with a kernel function to model nonlinear relationships.",
}


def model_definitions():
    """Return 20 model classes and small validation-tuned parameter grids."""
    return [
        ("Linear Regression", LinearRegression(), {"fit_intercept": [True, False]}),
        ("Ridge Regression", Ridge(), {"alpha": [0.1, 1.0, 10.0]}),
        ("Lasso Regression", Lasso(max_iter=20000, random_state=RANDOM_STATE), {"alpha": [0.0001, 0.001, 0.01]}),
        ("Elastic Net", ElasticNet(max_iter=20000, random_state=RANDOM_STATE), {"alpha": [0.0001, 0.001], "l1_ratio": [0.2, 0.8]}),
        ("Bayesian Ridge", BayesianRidge(), {"alpha_1": [1e-6, 1e-5], "lambda_1": [1e-6, 1e-5]}),
        ("Huber Regression", HuberRegressor(max_iter=1000), {"epsilon": [1.35, 1.5], "alpha": [0.0001, 0.001]}),
        ("K-Nearest Neighbours", KNeighborsRegressor(), {"n_neighbors": [3, 7, 15], "weights": ["uniform", "distance"]}),
        ("Support Vector Regression", SVR(kernel="rbf"), {"C": [1.0, 10.0, 100.0], "epsilon": [0.05, 0.1]}),
        ("Decision Tree", DecisionTreeRegressor(random_state=RANDOM_STATE), {"max_depth": [None, 8, 16], "min_samples_leaf": [1, 3]}),
        ("Random Forest", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1), {"n_estimators": [100, 200], "max_depth": [None, 15], "min_samples_leaf": [1, 2]}),
        ("Extra Trees", ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1), {"n_estimators": [100, 200], "max_depth": [None, 15], "min_samples_leaf": [1, 2]}),
        ("Gradient Boosting", GradientBoostingRegressor(random_state=RANDOM_STATE), {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]}),
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=RANDOM_STATE), {"max_iter": [100, 200], "learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 31]}),
        ("AdaBoost", AdaBoostRegressor(random_state=RANDOM_STATE), {"n_estimators": [50, 100], "learning_rate": [0.03, 0.1, 0.5]}),
        ("Bagging Regressor", BaggingRegressor(random_state=RANDOM_STATE, n_jobs=-1), {"n_estimators": [25, 50], "max_samples": [0.7, 1.0]}),
        ("MLP Neural Network", MLPRegressor(random_state=RANDOM_STATE, max_iter=1000, early_stopping=True), {"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [0.0001, 0.001]}),
        ("Partial Least Squares", PLSRegression(max_iter=1000), {"n_components": [2, 5, 10]}),
        ("Kernel Ridge Regression", KernelRidge(kernel="rbf"), {"alpha": [0.1, 1.0], "gamma": [0.001, 0.01, 0.1]}),
        ("XGBoost", XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0), {"n_estimators": [150, 300], "max_depth": [3, 5], "learning_rate": [0.03, 0.1]}),
        ("LightGBM", LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1), {"n_estimators": [100, 200], "num_leaves": [15, 31], "learning_rate": [0.03, 0.1]}),
    ]


def metric_values(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        # sklearn returns MAPE as a ratio; multiply by 100 for percentage units.
        "MAPE_percent": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "R_squared": float(r2_score(y_true, y_pred)),
    }


def build_estimator(model_template, numeric_cols, categorical_cols):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    inner_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", clone(model_template)),
    ])
    # Log-transform and standardise the target for stable optimisation (especially
    # for the neural network), then automatically return predictions to price units.
    target_transformer = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, validate=False)),
        ("scale", StandardScaler()),
    ])
    return TransformedTargetRegressor(
        regressor=inner_pipeline,
        transformer=target_transformer,
        check_inverse=False,
    )


def nested_params(params):
    return {f"regressor__model__{key}": value for key, value in params.items()}


def save_plots(results_df, selected_name, selected_predictions, y_test):
    # Plot test metrics for descriptive comparison after all settings are locked.
    rmse_view = results_df.nsmallest(min(10, len(results_df)), "Test_RMSE").sort_values("Test_RMSE")
    plt.figure(figsize=(12, 6))
    plt.bar(rmse_view["Model"], rmse_view["Test_RMSE"])
    plt.ylabel("Test RMSE (SalePrice units; lower is better)")
    plt.title("Ten lowest test RMSE results")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "test_rmse_top10.png", dpi=160)
    plt.close()

    timing_view = results_df.sort_values("Final_training_time_seconds", ascending=False)
    plt.figure(figsize=(12, 6))
    plt.bar(timing_view["Model"], timing_view["Final_training_time_seconds"])
    plt.ylabel("Seconds (lower is faster)")
    plt.title("Final training time by model")
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_time_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 7))
    actual = np.asarray(y_test).reshape(-1)
    predicted = np.asarray(selected_predictions).reshape(-1)
    plt.scatter(actual, predicted, alpha=0.7)
    lo = float(min(actual.min(), predicted.min()))
    hi = float(max(actual.max(), predicted.max()))
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    plt.xlabel("Actual SalePrice")
    plt.ylabel("Predicted SalePrice")
    plt.title(f"Actual vs predicted: validation-selected {selected_name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "selected_model_actual_vs_predicted.png", dpi=160)
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download train.csv from Kaggle's House Prices competition and place it in the project's data folder."
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}' was not found. Check that you downloaded Kaggle's train.csv.")
    df = df.dropna(subset=[TARGET]).copy()
    y = pd.to_numeric(df[TARGET], errors="raise")
    X = df.drop(columns=[TARGET, "Id"], errors="ignore").copy()

    # MSSubClass is a coded building class, so treat it as categorical rather than a measured quantity.
    if "MSSubClass" in X.columns:
        X["MSSubClass"] = X["MSSubClass"].astype("string")

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if not numeric_cols and not categorical_cols:
        raise ValueError("No usable numeric or categorical predictor columns were found.")

    # Random split is appropriate here because these are separate home records, not a time series.
    # First hold out 40%; then divide that half equally to get 20% validation and 20% test.
    X_train, X_remaining, y_train, y_remaining = train_test_split(
        X, y, test_size=0.40, random_state=RANDOM_STATE, shuffle=True
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_remaining, y_remaining, test_size=0.50, random_state=RANDOM_STATE, shuffle=True
    )

    split_summary = {
        "dataset_file": str(DATA_PATH.relative_to(ROOT)),
        "dataset_rows": int(len(df)),
        "predictor_columns_before_encoding": int(X.shape[1]),
        "numeric_predictor_columns": int(len(numeric_cols)),
        "categorical_predictor_columns": int(len(categorical_cols)),
        "target": TARGET,
        "target_transform_during_training": "log1p followed by standardisation; predictions are inverse-transformed to SalePrice units",
        "split_method": "two-stage shuffled random split",
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "train_fraction_actual": float(len(X_train) / len(df)),
        "validation_fraction_actual": float(len(X_val) / len(df)),
        "test_fraction_actual": float(len(X_test) / len(df)),
        "random_state": RANDOM_STATE,
    }
    (OUT_DIR / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    print("\nDATA SPLIT")
    print(f"Train: {len(X_train):,} rows ({len(X_train)/len(df):.1%})")
    print(f"Validation: {len(X_val):,} rows ({len(X_val)/len(df):.1%})")
    print(f"Test: {len(X_test):,} rows ({len(X_test)/len(df):.1%})")
    print(f"Numeric predictors: {len(numeric_cols)} | categorical predictors: {len(categorical_cols)}")

    architecture_rows = [
        {"Model": name, "Architecture_summary": ARCHITECTURES[name]}
        for name, _, _ in model_definitions()
    ]
    pd.DataFrame(architecture_rows).to_csv(OUT_DIR / "model_architecture_reference.csv", index=False)

    results = []
    fitted_models = {}
    warning_log = []
    definitions = model_definitions()

    for model_number, (name, model_template, grid) in enumerate(definitions, start=1):
        print(f"\n[{model_number}/20] Tuning {name} ...", flush=True)
        tuning_start = time.perf_counter()
        best_val_rmse = float("inf")
        best_params = None
        failed_configs = 0
        successful_configs = 0

        for params in ParameterGrid(grid):
            candidate = build_estimator(model_template, numeric_cols, categorical_cols)
            candidate.set_params(**nested_params(params))
            candidate_key = json.dumps(params, default=str, sort_keys=True)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    candidate.fit(X_train, y_train)
                    val_predictions = candidate.predict(X_val)
                for w in caught:
                    warning_log.append(f"{name} | params={candidate_key} | {w.category.__name__}: {w.message}")
                if not np.all(np.isfinite(np.asarray(val_predictions))):
                    raise ValueError("Model produced non-finite validation predictions")
                val_rmse = float(np.sqrt(mean_squared_error(y_val, np.asarray(val_predictions).reshape(-1))))
                successful_configs += 1
                if val_rmse < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_params = params.copy()
            except Exception as exc:
                failed_configs += 1
                warning_log.append(f"{name} | params={candidate_key} | FAILED: {type(exc).__name__}: {exc}")

        tuning_seconds = time.perf_counter() - tuning_start
        if best_params is None:
            print(f"  FAILED: no parameter setting completed successfully. See outputs/model_warnings.txt")
            continue

        final_model = build_estimator(model_template, numeric_cols, categorical_cols)
        final_model.set_params(**nested_params(best_params))
        fit_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught_final:
            warnings.simplefilter("always")
            final_model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - fit_start
        for w in caught_final:
            warning_log.append(f"{name} | final fit | {w.category.__name__}: {w.message}")

        val_pred_final = final_model.predict(X_val)
        test_pred = final_model.predict(X_test)
        val_metrics = metric_values(y_val, val_pred_final)
        test_metrics = metric_values(y_test, test_pred)

        # Warm up once, then time repeated full-test batch predictions and one-row predictions.
        # Some libraries issue harmless feature-name warnings for the transformed dense arrays;
        # collect them in the log rather than flooding the terminal during timing runs.
        with warnings.catch_warnings(record=True) as timing_warnings:
            warnings.simplefilter("always")
            final_model.predict(X_test.iloc[:1])
            batch_times = []
            for _ in range(10):
                t0 = time.perf_counter()
                final_model.predict(X_test)
                batch_times.append(time.perf_counter() - t0)
            median_batch_seconds = float(np.median(batch_times))

            single_row_times = []
            for i in range(min(30, len(X_test))):
                row = X_test.iloc[[i]]
                t0 = time.perf_counter()
                final_model.predict(row)
                single_row_times.append((time.perf_counter() - t0) * 1000.0)
            median_single_row_ms = float(np.median(single_row_times))
        for w in timing_warnings:
            warning_log.append(f"{name} | inference timing | {w.category.__name__}: {w.message}")

        row = {
            "Model": name,
            "Best_hyperparameters": json.dumps(best_params, default=str, sort_keys=True),
            "Successful_validation_configurations": successful_configs,
            "Failed_configurations": failed_configs,
            "Validation_RMSE": val_metrics["RMSE"],
            "Validation_MAE": val_metrics["MAE"],
            "Validation_MAPE_percent": val_metrics["MAPE_percent"],
            "Validation_R_squared": val_metrics["R_squared"],
            "Test_RMSE": test_metrics["RMSE"],
            "Test_MAE": test_metrics["MAE"],
            "Test_MAPE_percent": test_metrics["MAPE_percent"],
            "Test_R_squared": test_metrics["R_squared"],
            "Hyperparameter_search_time_seconds": float(tuning_seconds),
            "Final_training_time_seconds": float(train_seconds),
            "Test_batch_prediction_time_seconds_median": median_batch_seconds,
            "Average_batch_inference_ms_per_row": float(median_batch_seconds / len(X_test) * 1000.0),
            "Single_row_prediction_latency_ms_median": median_single_row_ms,
            "Train_rows": int(len(X_train)),
            "Validation_rows": int(len(X_val)),
            "Test_rows": int(len(X_test)),
        }
        results.append(row)
        fitted_models[name] = final_model
        print(
            f"  validation RMSE={val_metrics['RMSE']:.2f} | test RMSE={test_metrics['RMSE']:.2f} | "
            f"fit={train_seconds:.3f}s | batch inference={median_batch_seconds:.4f}s"
        )

    if not results:
        raise RuntimeError("No models completed. Review outputs/model_warnings.txt and package installation.")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("Test_RMSE", ascending=True).reset_index(drop=True)
    results_df.to_csv(OUT_DIR / "model_comparison_results.csv", index=False)
    (OUT_DIR / "model_warnings.txt").write_text("\n".join(warning_log), encoding="utf-8")

    # Model choice is based on validation RMSE, not test performance.
    selected_row = min(results, key=lambda item: item["Validation_RMSE"])
    selected_name = selected_row["Model"]
    selected_model = fitted_models[selected_name]
    selected_predictions = np.asarray(selected_model.predict(X_test)).reshape(-1)
    pd.DataFrame({
        "Actual_SalePrice": np.asarray(y_test).reshape(-1),
        "Predicted_SalePrice": selected_predictions,
        "Absolute_Error": np.abs(np.asarray(y_test).reshape(-1) - selected_predictions),
        "Absolute_Percentage_Error": np.abs(
            (np.asarray(y_test).reshape(-1) - selected_predictions) / np.asarray(y_test).reshape(-1)
        ) * 100.0,
    }, index=X_test.index).to_csv(OUT_DIR / "validation_selected_model_test_predictions.csv", index_label="source_row_index")
    joblib.dump(selected_model, OUT_DIR / "validation_selected_model.joblib")
    save_plots(results_df, selected_name, selected_predictions, y_test)

    try:
        import xgboost, lightgbm
        external_versions = {
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
        }
    except Exception:
        external_versions = {}

    run_details = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model_by_validation_RMSE": selected_name,
        "selected_model_validation_RMSE": float(selected_row["Validation_RMSE"]),
        "selected_model_test_metrics": {
            "RMSE": float(selected_row["Test_RMSE"]),
            "MAE": float(selected_row["Test_MAE"]),
            "MAPE_percent": float(selected_row["Test_MAPE_percent"]),
            "R_squared": float(selected_row["Test_R_squared"]),
        },
        "operating_system": platform.platform(),
        "processor": platform.processor() or "Not reported by operating system",
        "logical_cpu_count": __import__("os").cpu_count(),
        "python_version": sys.version,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "other_model_library_versions": external_versions,
        "data_split": split_summary,
        "model_count_successful": int(len(results)),
        "model_count_requested": 20,
        "test_metrics_are_for_comparison_only": "Tune hyperparameters using validation RMSE; do not tune again using test metrics.",
    }
    (OUT_DIR / "run_details.json").write_text(json.dumps(run_details, indent=2, default=str), encoding="utf-8")

    print("\nDONE")
    print(f"Models completed: {len(results)} / 20")
    print(f"Model selected by validation RMSE: {selected_name}")
    print("Results table: outputs/model_comparison_results.csv")
    print("Report figures: outputs/*.png")
    print("Run information: outputs/run_details.json")
    print("Architecture table: outputs/model_architecture_reference.csv")
    if failed_model_count := 20 - len(results):
        print(f"WARNING: {failed_model_count} model(s) did not complete. Check outputs/model_warnings.txt before submitting.")


if __name__ == "__main__":
    main()
