# Regression project: 20-model comparison (Windows)

This starter project compares 20 regression models using Kaggle's **House Prices - Advanced Regression Techniques** dataset. The target is `SalePrice`, the continuous dollar sale price of a house.

## 1. Software to install

Required:
- Windows 10 or Windows 11.
- Python 3.12 or 3.13, installed from https://www.python.org/downloads/windows/ . During installation, tick **Add python.exe to PATH** if that option appears.
- Visual Studio Code: https://code.visualstudio.com/ .
- In VS Code Extensions, install Microsoft's **Python** extension and the **Jupyter** extension. You can run the provided `.py` script directly; Jupyter is useful if you want to divide your work into notebook cells.
- Microsoft Word (or LibreOffice Writer) for the final report; Excel (or LibreOffice Calc) is useful for reviewing the CSV results.

Python packages are listed in `requirements.txt`. The project uses scikit-learn, XGBoost and LightGBM, so you do not need to install each model separately by hand.

## 2. Download the dataset

1. Open https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data .
2. Sign in to Kaggle and join/accept the competition rules if prompted.
3. Download the data and extract the archive.
4. Copy **`train.csv`** into this project's `data` folder so the path is `data/train.csv`.
5. Keep `data_description.txt` for understanding the variables; it does not need to be in the `data` folder for the script to run.

Important: use **`train.csv`** because it contains the labelled `SalePrice` target. The competition's separate `test.csv` has no `SalePrice`, so it cannot be used to calculate this assignment's test metrics. The script creates its own 60/20/20 split from `train.csv`.

## 3. Set up the project in Windows PowerShell

1. Extract this ZIP to a folder such as `C:\Users\YourName\Documents\regression_20_models`.
2. Open that folder in VS Code: **File → Open Folder**.
3. Select **Terminal → New Terminal**. Make sure the terminal is PowerShell and that the current folder is the project folder.
4. Create a dedicated Python environment:

```powershell
py -3.12 -m venv .venv
```

If your Python launcher does not recognise `-3.12` but Python 3.13 is installed, use `py -3.13 -m venv .venv` instead.

5. Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`, or follow Microsoft's documented PowerShell execution-policy guidance. Do not change system-wide security settings unnecessarily.

6. Upgrade pip and install the libraries:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

7. In VS Code press `Ctrl+Shift+P`, type **Python: Select Interpreter**, and select the interpreter inside this project's `.venv` folder.
8. Verify that the dataset is present at `data\train.csv`.

## 4. Run all models

In the activated terminal, run:

```powershell
python run_regression.py
```

The script can take several minutes depending on the computer, because it tries a set of hyperparameter combinations for each model. It prints progress as it goes. Run on AC power if using a laptop, close other heavy applications, and do not run different experiments concurrently if you need reliable timing comparisons.

If a package installation fails, first check that the `.venv` is activated and install the packages from `requirements.txt` again. Do not proceed with a partial run without checking the output logs.

## 5. Exact split and evaluation method

- Training: 60% of `train.csv`.
- Validation: 20%.
- Test: 20%.
- Split method: shuffled random split with a fixed seed of 42, suitable for this tabular dataset (not a time series).
- Hyperparameters: select the best configuration for each model using **validation RMSE** only.
- Final comparison: calculate RMSE, MAE, MAPE and R-squared on the untouched test partition for the selected configuration of each model.
- Preprocessing: numerical missing values are filled with the training-set median; categorical missing values are filled with the training-set most-frequent value; categories are one-hot encoded; numerical predictors are standardised. These steps are placed inside pipelines so the imputation/scaling/encoding are fitted only on training data for each candidate.
- Target transformation: models are trained on `log(1 + SalePrice)` because house prices are often right-skewed. Predictions are converted back to the original SalePrice scale before any reported metrics are calculated. RMSE and MAE are therefore in the target's dollar units.
- Identifier: the `Id` column is dropped because it is a row identifier, not a property measurement. `MSSubClass` is treated as a category.

Do not tune additional settings after studying test results. That would turn the test set into another validation set.

## 6. The 20 model architectures

| # | Model | Basic architecture / idea |
|---:|---|---|
| 1 | Linear Regression | Learns a weighted linear sum of features by minimising squared errors. |
| 2 | Ridge Regression | Linear model with L2 regularisation to shrink coefficients and reduce overfitting. |
| 3 | Lasso Regression | Linear model with L1 regularisation; some coefficients can become zero. |
| 4 | Elastic Net | Combines L1 and L2 regularisation. |
| 5 | Bayesian Ridge | Linear regression with probability-based priors on coefficients and noise. |
| 6 | Huber Regression | Robust linear regression that reduces the influence of large residuals. |
| 7 | K-Nearest Neighbours | Predicts from nearby examples in feature space. |
| 8 | Support Vector Regression | Finds a function within a tolerated error margin; the RBF kernel models nonlinear relationships. |
| 9 | Decision Tree | Repeated feature-based splits create leaf regions that predict a value. |
| 10 | Random Forest | Averages many trees trained with sample and feature randomness. |
| 11 | Extra Trees | Tree ensemble with extra randomness in split selection. |
| 12 | Gradient Boosting | Adds trees sequentially to improve on earlier residual errors. |
| 13 | Histogram Gradient Boosting | Gradient-boosted trees using histogram-binned features for split search. |
| 14 | AdaBoost | Combines weak learners and shifts emphasis toward poorly fitted observations. |
| 15 | Bagging Regressor | Fits base estimators on resampled training data and averages predictions. |
| 16 | MLP Neural Network | Feed-forward neural network with hidden layers, nonlinear activation and learned weights. |
| 17 | Partial Least Squares (PLS) | Projects correlated inputs into a smaller set of components related to the target. |
| 18 | Kernel Ridge Regression | Uses a kernel function plus ridge-style regularisation to learn nonlinear relationships. |
| 19 | XGBoost | Optimised regularised gradient-boosted decision trees. |
| 20 | LightGBM | Histogram-based gradient-boosted trees with leaf-wise growth. |

For XGBoost and LightGBM, this starter applies the same one-hot-encoded predictor matrix as the other models to keep preprocessing consistent.

## 7. Metrics: what they mean

- **RMSE (Root Mean Squared Error):** typical error in target units, with stronger penalties for large mistakes. Lower is better.
- **MAE (Mean Absolute Error):** average absolute prediction error in target units. Lower is better.
- **MAPE (Mean Absolute Percentage Error):** average absolute error as a percentage of the actual value. Lower is better. The script multiplies scikit-learn's MAPE ratio by 100 to display a percentage.
- **R-squared (R²):** proportion of target variation explained relative to predicting the mean. Closer to 1 is generally better; 0 is about the mean-prediction baseline; negative can be worse than that baseline.

MAPE can be misleading when actual targets are zero or near zero. SalePrice values in this dataset are positive, but mention this general limitation in the report.

## 8. Training and inference time

- `Hyperparameter_search_time_seconds`: wall-clock duration of the candidate search, including candidate fitting and validation predictions.
- `Final_training_time_seconds`: elapsed time to fit the chosen configuration on the 60% training partition, including preprocessing.
- `Test_batch_prediction_time_seconds_median`: median elapsed time to predict all rows in the 20% test partition, measured over 10 repeats after warm-up.
- `Average_batch_inference_ms_per_row`: the batch prediction time divided by the number of test rows, expressed as milliseconds per row.
- `Single_row_prediction_latency_ms_median`: median time to predict one row, sampled across up to 30 test rows; this approximates single-record latency and includes preprocessing.

Timing depends on CPU, memory, software versions and background processes. Record your computer's CPU/RAM and keep the conditions the same for all models. Do not present a timing number without its unit and measurement method.

## 9. Output files created by the script

All outputs are written into `outputs`:

- `model_comparison_results.csv` — validation and test metrics, hyperparameters, tuning time, final training time and inference timing for each successful model.
- `model_architecture_reference.csv` — architecture summaries for the models.
- `split_summary.json` — actual split sizes and preprocessing context.
- `run_details.json` — chosen model (selected by validation RMSE), platform and library versions.
- `model_warnings.txt` — warnings and any failed configurations. Review this before reporting that all 20 models completed.
- `validation_selected_model.joblib` — fitted model selected using validation RMSE.
- `validation_selected_model_test_predictions.csv` — actual and predicted prices plus errors for the selected model on test data.
- `test_rmse_top10.png`, `training_time_comparison.png`, `selected_model_actual_vs_predicted.png` — plots for your report.

A complete successful run must show **20 / 20 models completed**. If fewer completed, report it honestly and resolve the failures or explicitly identify the limitation; don't fabricate missing results.

## 10. Submission checklist

- [ ] Cite the Kaggle dataset and identify the source file used.
- [ ] State the target variable and why this is regression.
- [ ] Include the 60/20/20 split and actual row counts.
- [ ] Explain missing-value handling, categorical encoding, scaling and target transformation.
- [ ] Explain each of the 20 architectures in your own words.
- [ ] Include the parameter search space and chosen hyperparameters for every model.
- [ ] Present validation and test metrics clearly, with units.
- [ ] Compare training time and inference time, including the method and hardware.
- [ ] Include plots and discuss accuracy-versus-speed trade-offs.
- [ ] Discuss limitations and avoid claiming that test data was used for tuning.
- [ ] Attach the results CSV and code/notebook as appendices or supplemental files if permitted.
