# GitHub upload checklist

## 1. Upload these repository-root files
- [x] `ANN_leave_one_group_out.py`
- [x] `GUI.py`
- [x] `README.md`
- [x] `requirements.txt`
- [x] `.gitignore`
- [x] `LJMU Logo.png`
- [ ] `Final_ML_Excel_2.xlsx` — only if redistribution is permitted

## 2. Upload these grouped-validation outputs
Folder: `ANN_leave_one_group_out_results/`

- [x] `evaluation_summary.json`
- [x] `outer_fold_metrics.csv`
- [x] `ANN_Outer_Fold_Metrics.xlsx`
- [x] `outer_predictions.csv`
- [x] `ANN_Outer_Predictions.xlsx`
- [x] `ANN_Observed_vs_Predicted.png`
- [x] `ANN_Observed_vs_Predicted_95PB.png`
- [x] `ANN_Descriptive_Error_Bands.json`
- [x] `outer_observed_vs_predicted.png`
- [x] `empirical_fold_metrics.csv`
- [x] `output_manifest.json`
- [x] `prepared_unfiltered_data.csv` (optional if source data are already public/shareable)

## 3. Copy these from your LOCAL completed run
Folder: `ANN_leave_one_group_out_results/deployment_refit/`

### Mandatory for GUI
- [ ] `ann_model.pth`
- [ ] `ann_x_scaler.joblib`
- [ ] `ann_y_scaler.joblib`
- [ ] `ann_feature_cols.json`
- [ ] `ann_model_metadata.json`
- [ ] `ANN_SHAP_Beeswarm_Percent.png`

### Strongly recommended for reproducibility
- [ ] `ANN_SHAP_Normalized_Contribution_Percent.png`
- [ ] `ANN_SHAP_Bar_PercentStrain.png`
- [ ] `ANN_SHAP_feature_importance_percent.xlsx`
- [ ] `ANN_SHAP_values_percent_output.xlsx`
- [ ] `ANN_SHAP_explained_rows.xlsx`
- [ ] `ANN_SHAP_background_rows.xlsx`
- [ ] `ANN_SHAP_metadata.json`
- [ ] `ANN_Optimization_Process_Fig13Style.png`
- [ ] `ANN_CV_Learning_Curve.png`
- [ ] `ANN_CV_Learning_Curve.csv`
- [ ] `ANN_CV_Learning_Curve.xlsx`
- [ ] `ANN_Deployment_Fitted_Predictions.xlsx`
- [ ] `ANN_Training_Observed_vs_Predicted.png`
- [ ] `learning_curve.csv`
- [ ] `optuna_trials.csv`

## 4. Do NOT use these old files as the current deployment
- `decision_tree_model.joblib`
- `mean_std_values.csv`
- old `feature_cols.json`
- old Decision Tree GUI
- old SHAP image from the Decision Tree/random-split workflow

## 5. Fold folders
`fold_001` through `fold_005` are not required for a compact repository.
Keep them locally or archive them separately if you want complete audit-level outputs.
