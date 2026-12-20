# S2 Table A. Fixed model settings

Settings not varied in tuning are shown. The complete executable definitions are in code/R1_model.py.


| model | setting | value |
| --- | --- | --- |
| All models | Features | 89 chronological pre-match features |
| All models | Feature screening | Training missingness <= 50% |
| All models | Imputation | Training median, fitted per temporal split |
| All models | Random seed | 42 |
| All models | Evaluation classes | H=0, D=1, A=2 |
| Logistic regression | Solver / max_iter / tol | lbfgs / 5000 / 0.0001 |
| Logistic regression | C / penalty / class_weight | 0.01 / L2 (scikit-learn default) / None |
| Logistic regression | Scaling | StandardScaler fitted on training rows |
| Random forest | n_estimators / max_depth | 300 / 6 |
| Random forest | min_samples_leaf / min_samples_split | 50 / 2 |
| Random forest | max_features / criterion / bootstrap | sqrt / gini / True |
| Random forest | Probability aggregation | Mean leaf class frequencies |
| Random forest | n_jobs / oob_score | -1 / False |
| LightGBM | n_estimators / max_depth / num_leaves | 100 / 3 / 7 |
| LightGBM | learning_rate / objective | 0.05 / automatic multiclass |
| LightGBM | subsample / subsample_freq | 0.7 / 1 |
| LightGBM | colsample_bytree | 0.5 |
| LightGBM | reg_alpha / reg_lambda | 0.0 / 5.0 |
| LightGBM | min_child_samples / min_child_weight | 20 / 0.001 |
| LightGBM | min_split_gain / boosting_type | 0.0 / gbdt |
| MLP | hidden_layer_sizes / alpha | (32, 16) / 0.5 |
| MLP | solver / activation | adam / relu |
| MLP | batch_size / learning_rate_init | auto / 0.001 |
| MLP | max_iter / n_iter_no_change / tol | 500 / 10 / 0.0001 |
| MLP | early_stopping / validation_fraction | True / 0.1 |
| MLP | Adam beta_1 / beta_2 / epsilon | 0.9 / 0.999 / 1e-8 |
| MLP | Scaling | StandardScaler fitted on training rows |
| XGBoost (reference) | n_estimators / max_depth / learning_rate | 100 / 2 / 0.05 |
| XGBoost (reference) | objective / tree_method / eval_metric | multi:softprob / hist / mlogloss |
| XGBoost (reference) | subsample / colsample_bytree | 0.7 / 0.5 |
| XGBoost (reference) | reg_alpha / reg_lambda / min_child_weight | 1.0 / 5.0 / 20 |
| XGBoost (reference) | early_stopping_rounds / n_jobs | None / 1 |
| Class-weighted variant | Weights | 1 / (3 x training class frequency), applied to samples |
