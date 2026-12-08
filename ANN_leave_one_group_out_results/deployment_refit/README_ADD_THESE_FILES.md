# Files to copy into this folder

Copy the following files DIRECTLY from your completed local run:

`ANN_leave_one_group_out_results/deployment_refit/`

Required by `GUI.py`:
- `ann_model.pth`
- `ann_x_scaler.joblib`
- `ann_y_scaler.joblib`
- `ann_feature_cols.json`
- `ann_model_metadata.json`
- `ANN_SHAP_Beeswarm_Percent.png`

Recommended for reproducibility / paper evidence:
- `ANN_SHAP_Normalized_Contribution_Percent.png`
- `ANN_SHAP_Bar_PercentStrain.png`
- `ANN_SHAP_feature_importance_percent.xlsx`
- `ANN_SHAP_values_percent_output.xlsx`
- `ANN_SHAP_explained_rows.xlsx`
- `ANN_SHAP_background_rows.xlsx`
- `ANN_SHAP_metadata.json`
- `ANN_Optimization_Process_Fig13Style.png`
- `ANN_CV_Learning_Curve.png`
- `ANN_CV_Learning_Curve.csv`
- `ANN_CV_Learning_Curve.xlsx`
- `ANN_Deployment_Fitted_Predictions.xlsx`
- `ANN_Training_Observed_vs_Predicted.png`
- `learning_curve.csv`
- `optuna_trials.csv`

Do NOT substitute the older Decision Tree files (`decision_tree_model.joblib`,
`mean_std_values.csv`, old `feature_cols.json`) because the new GUI is designed
for the ANN deployment refit.
