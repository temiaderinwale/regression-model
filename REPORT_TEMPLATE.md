# Comparative Evaluation of 20 Machine-Learning Models for Regression

**Student:** [Your name]  
**Course / programme:** [Course name]  
**Date:** [Submission date]  
**Operating system:** Windows [10/11 version]  
**Computer specifications:** [CPU, RAM, Python version]

## Abstract

This project compares 20 regression algorithms for predicting house sale prices using Kaggle's House Prices – Advanced Regression Techniques dataset. The continuous target is `SalePrice`. The data was split into 60% training, 20% validation and 20% test partitions. Hyperparameters were chosen using validation RMSE, and each selected configuration was evaluated on the held-out test set using RMSE, MAE, MAPE and R-squared. Training time and inference latency were also measured. The best validation-selected model was [model name]. Its test RMSE was [value], MAE was [value], MAPE was [value]%, and R-squared was [value].

## 1. Introduction and objective

Explain what regression is, why house-price prediction is a regression problem, and why comparing multiple algorithms is useful. State the objectives: evaluate predictive performance, tune hyperparameters using validation data, compare computation time, and identify a suitable accuracy/efficiency trade-off.

## 2. Dataset description

- **Source:** Kaggle, House Prices – Advanced Regression Techniques (insert dataset link and access date).
- **Input file:** `train.csv`.
- **Target:** `SalePrice`, a continuous numerical value measured in sale-price units (dollars in the source dataset).
- **Number of original rows:** [from `outputs/split_summary.json`].
- **Number of predictors before encoding:** [value].
- **Numerical predictors:** [value].
- **Categorical predictors:** [value].
- **Missing data:** describe the amount/pattern observed and the chosen imputation approach.
- **Initial exploration:** summarise the target distribution, notable variables, and any quality checks.

Include one target-distribution plot if available. Mention that `Id` was excluded as an identifier and `MSSubClass` was treated as a category.

## 3. Methodology

### 3.1 Data split

Describe the fixed-seed random split. Insert actual counts from `outputs/split_summary.json`.

| Partition | Percentage | Actual rows |
|---|---:|---:|
| Training | 60% | [value] |
| Validation | 20% | [value] |
| Test | 20% | [value] |
| Total | 100% | [value] |

Explain that the training partition was used to fit candidate models, validation RMSE to select hyperparameters, and the test partition for final comparison. State that test results were not used to tune the models.

### 3.2 Preprocessing

Document the operations in order:
1. Split inputs and target (`SalePrice`); drop the `Id` identifier.
2. Impute numerical missing values with the training partition's median.
3. Impute categorical missing values with the training partition's most frequent category.
4. One-hot encode categories, ignoring previously unseen categories at prediction time.
5. Standardise numerical predictors for models sensitive to scale.
6. Train on a standardised `log(1 + SalePrice)` target to reduce skew and stabilise optimisation; inverse-transform predictions to the original price scale before calculating metrics.

Explain that preprocessing was fitted inside model pipelines to prevent information leakage from validation and test partitions.

### 3.3 Model architectures

Describe all 20 algorithms. For each, explain its basic architecture, what it learns, an advantage, and a limitation. Use `outputs/model_architecture_reference.csv` as a reminder, but write the explanation in your own words.

### 3.4 Hyperparameter selection

Explain that each candidate setting was trained on the training partition and compared using validation RMSE. The lowest validation RMSE was selected for each model. List the search space used and the chosen parameters from `outputs/model_comparison_results.csv`.

### 3.5 Metrics

Define all four measures and state which direction is better:
- RMSE — lower is better; errors are in original target units.
- MAE — lower is better; average absolute error in original target units.
- MAPE — lower is better; reported as a percentage.
- R-squared — closer to 1 is generally better; can be negative.

### 3.6 Efficiency measurements

Define final training time, full-test-batch prediction time, average batch inference time per row, and single-row prediction latency. State CPU, RAM, operating system, Python/library versions, and that all algorithms were run on the same machine under similar conditions.

## 4. Results

### 4.1 Predictive performance

Insert a table of all 20 models. Include at minimum:

| Model | Best hyperparameters | Validation RMSE | Test RMSE | Test MAE | Test MAPE (%) | Test R² |
|---|---|---:|---:|---:|---:|---:|
| [Model 1] | [parameters] | [ ] | [ ] | [ ] | [ ] | [ ] |
| ... | ... | ... | ... | ... | ... | ... |

Use actual values from `outputs/model_comparison_results.csv`. Include units for RMSE and MAE.

### 4.2 Training time and inference speed

| Model | Hyperparameter search (s) | Final training time (s) | Test-batch prediction time (s) | Batch-average inference (ms/row) | Single-row latency (ms) |
|---|---:|---:|---:|---:|---:|
| [Model 1] | [ ] | [ ] | [ ] | [ ] | [ ] |
| ... | ... | ... | ... | ... | ... |

Insert `training_time_comparison.png` and discuss differences in measured time.

### 4.3 Plots

Include and interpret:
- `test_rmse_top10.png` — test RMSE comparison.
- `training_time_comparison.png` — fit-time comparison.
- `selected_model_actual_vs_predicted.png` — prediction behaviour for the model chosen from validation results.

Discuss whether low RMSE aligns with low MAE, MAPE and high R². Note any model that appears accurate but relatively slow.

## 5. Discussion

Address:
1. Which model had the lowest validation RMSE, and what was its final test performance?
2. Which models offered the strongest accuracy-versus-speed trade-off?
3. Did the more complex models consistently outperform the simpler linear models?
4. Did training time and prediction latency follow the same ranking?
5. What model limitations, warnings or failed parameter configurations were observed?
6. For this dataset, how might the results change with more data, better feature engineering, or native categorical handling?

Do not claim that one model is universally best; conclusions apply to this dataset, split, preprocessing, search space, software and hardware.

## 6. Limitations and threats to validity

Discuss at least the following: the dataset has a finite number of examples; one random split may produce different results under another seed; the hyperparameter grids are limited rather than exhaustive; timing depends on computer and software environment; MAPE has known limitations for zero or near-zero targets; the one-hot preprocessing is shared across algorithms rather than individually optimised for each; and the Kaggle competition's separate `test.csv` was not used because it lacks target labels.

## 7. Conclusion

Summarise what the comparison found, identify the validation-selected model and its test metrics, and state which models were most practical when both accuracy and execution time mattered. Do not invent results: all final numbers must come from the actual run outputs.

## References

1. Kaggle. *House Prices – Advanced Regression Techniques*. [Insert the dataset/competition URL and access date].
2. Scikit-learn documentation. [Cite the model and metric documentation used].
3. XGBoost documentation. [If used].
4. LightGBM documentation. [If used].

## Appendix / supplementary files

Attach the Python source code or notebook, `model_comparison_results.csv`, `model_architecture_reference.csv`, and any additional outputs required by the instructor. Include warnings if any models failed; never invent missing results.
