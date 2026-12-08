"""Standalone replacement for the supplied preprocessing + ANN evaluation.
Install: pip install numpy pandas openpyxl scikit-learn torch optuna joblib matplotlib seaborn scipy shap
Run: python ANN_leave_one_group_out.py
Use the ORIGINAL, unfiltered Final_ML_Excel_2.xlsx, not the old Train/Validation export.
StudyID and physical TestID must come from experimental provenance when available.

OUTPUT GUIDE
- fold_001/, fold_002/, ...: optimization plots/trials, inner learning curves,
  fitted-training/outer-test scatter plots and descriptive 95% error bands,
  original-scale/log-scale metrics, prediction Excel files, empirical comparison,
  RF baseline, compatible Train/Validation workbook, scalers and fold ANN weights.
- deployment_refit/: final all-data model and GUI scalers/metadata, optimization
  and learning-curve plots, SHAP beeswarm/bar/normalized plots, values and importance
  Excel files. SHAP explains the all-data refit, not an independent test result.
- preprocessing/: histograms/lognormal fit, heatmap, corner plot, correlations,
  RF feature importance, transformation plots, skewness and prepared-data Excel.
- root: pooled outer predictions/metrics/plots and an output manifest.

RUNTIME SETTINGS (training budget unchanged)
- RUN_EDA=False skips preprocessing figures; set True when you need them.
- RUN_FOLD_LEARNING_CURVES=False skips extra diagnostic fits for each outer fold.
  A final inner grouped learning-curve figure is still produced in deployment_refit/.
- SHAP uses 50 background rows, 150 explained rows, and 150 coalition samples.
  Predictions are unaffected; explanation estimates are less precise than before.
- N_TRIALS and EPOCH_CHOICES are unchanged from the full-output grouped script.
- All other ANN reports and the GUI deployment bundle remain enabled.

No previous randomly
split workbook is reused. Keep original output folders for comparison.
With OUTER_GROUP='StudyID', add verified StudyID values first. With only two studies,
inner tuning necessarily uses lower-level sample/test groups within the training
study, so it cannot itself establish cross-study transferability.
EPOCH_CHOICES replaces validation-driven early stopping; epochs are selected using
inner groups only. N_TRIALS=30 is a practical default (original code used 500).
The *_95PB.png filenames are retained for familiarity, but their legends explicitly
identify same-data descriptive error bands, not calibrated prediction intervals.
Density conversion assumes the g/cm3 column is correctly labelled. The target must
be decimal strain, as in the supplied script; percent conversion is for plots only.
"""
from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import optuna
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import lognorm, skew
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

INPUT_FILE = 'Final_ML_Excel_2.xlsx'
SHEET = None  # Prefer Final_Dataset, then ML_dataset, then first sheet.
OUTER_GROUP = 'Sample'  # 'Sample', 'TestID', or 'StudyID'; never an input feature.
N_TRIALS = 20  # Start here; the original 500 trials can be very expensive.
EPOCH_CHOICES = [100, 200, 400, 800]
SEED = 42
EPS = 1e-6
SAVE_DEPLOYMENT_MODEL = True  # Separate refit after all unbiased outer predictions.
RUN_SHAP = True
RUN_EDA = False  # Set True once if you still need preprocessing figures.
RUN_FOLD_LEARNING_CURVES = False  # Diagnostic ANN reruns; not used for evaluation.
N_BACKGROUND = 50
N_EXPLAIN = 150
SHAP_NSAMPLES = 150
FIGURE_DPI = 300  # Set 1000 for the original export resolution.
SHOW_FIGURES = False  # All figures are always saved.
OUTPUT = Path('ANN_leave_one_group_out_results')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FEATURES = ['Confining_pressure (kPa)', 'CSR', 'Natural_density (kg/m3)',
            'Water_content (%)', 'Liquid_limit (%)', 'Plastic_limit (%)',
            'Plasticity_index', 'log10_N_cycles']
TARGET = 'Cumulative_strain'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_data():
    xls = pd.ExcelFile(INPUT_FILE)
    sheet = SHEET or next((s for s in ['Final_Dataset', 'ML_dataset']
                           if s in xls.sheet_names), xls.sheet_names[0])
    df = pd.read_excel(xls, sheet_name=sheet)
    df.insert(0, 'SourceExcelRow', np.arange(len(df)) + 2)
    if 'Natural_density (kg/m3)' not in df and 'Natural_density (g/cm3)' in df:
        df['Natural_density (kg/m3)'] = pd.to_numeric(
            df['Natural_density (g/cm3)'], errors='raise') * 1000.0
    required = ['Sample', 'N_cycles', TARGET] + FEATURES[:-1]
    if OUTER_GROUP == 'StudyID':
        required.append('StudyID')
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f'Missing columns: {missing}. Add verified provenance IDs if needed.')
    # Fail explicitly rather than silently dropping difficult observations.
    group_cols = ['Sample'] + (['StudyID'] if 'StudyID' in df else [])
    for col in dict.fromkeys(group_cols):
        if col in df:
            if df[col].isna().any() or df[col].astype(str).str.strip().eq('').any():
                raise ValueError(f'Missing group label in {col}')
            df[col] = df[col].astype(str).str.strip()
    for col in ['N_cycles', TARGET] + FEATURES[:-1]:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f'Non-finite data in {col}')
    if (df.N_cycles <= 0).any() or (df[TARGET] < 0).any():
        raise ValueError('N_cycles must be positive and strain nonnegative.')
    df['log10_N_cycles'] = np.log10(df.N_cycles)
    df['y_log10'] = np.log10(df[TARGET] + EPS)
    # Do NOT fit IsolationForest/scalers on the complete database.
    # No automatic outlier deletion is used: every outer test observation is retained.
    id_cols = (['StudyID'] if 'StudyID' in df else []) + [
        'Sample', 'Confining_pressure (kPa)', 'CSR']
    if 'TestID' not in df:
        # Conservative grouping: repeated physical tests at this condition stay together.
        # This is a condition ID, not proof of a unique physical specimen/test.
        df['TestID'] = pd.MultiIndex.from_frame(df[id_cols]).factorize()[0].astype(str)
        print('TestID constructed from', id_cols,
              '; repeats at the same condition are grouped together.')
    else:
        if df.TestID.isna().any() or df.TestID.astype(str).str.strip().eq('').any():
            raise ValueError('Missing TestID')
        # Local IDs in separate studies must not collide.
        ids = (['StudyID'] if 'StudyID' in df else []) + ['TestID']
        df['TestID'] = pd.MultiIndex.from_frame(df[ids]).factorize()[0].astype(str)
    # Check supplied TestID does not span multiple soil/stress/CSR conditions.
    for col in id_cols:
        if df.groupby('TestID')[col].nunique().gt(1).any():
            raise ValueError(f'TestID spans multiple {col} values; fix provenance IDs.')
    if OUTER_GROUP not in df:
        raise ValueError(f'Add verified {OUTER_GROUP} labels to the original workbook.')
    if df[OUTER_GROUP].nunique() < 2:
        raise ValueError('At least two outer groups are required.')
    # An outer split must never divide a complete curve.
    if df.groupby('TestID')[OUTER_GROUP].nunique().gt(1).any():
        raise ValueError('A TestID crosses outer groups; fix identifiers.')
    return df.reset_index(drop=True)


class TabularMLP(nn.Module):
    def __init__(self, in_features, width, depth, dropout, activation):
        super().__init__()
        act = {'relu': nn.ReLU, 'gelu': nn.GELU}[activation]
        layers = []
        for i in range(depth):
            layers += [nn.Linear(in_features if i == 0 else width, width), act()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x)


def fit_model(train, params, seed, monitor=None):
    """Uses training data only: no outer-test-based early stopping/scheduling."""
    seed_all(seed)
    sx, sy = StandardScaler(), StandardScaler()
    x = sx.fit_transform(train[FEATURES]).astype(np.float32)
    y = sy.fit_transform(train[['y_log10']]).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=params['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = TabularMLP(len(FEATURES), params['width'], params['depth'],
                       params['dropout'], params['activation']).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'],
                                  weight_decay=params['weight_decay'])
    history = []
    valid_history = []
    if monitor is not None:
        vx = torch.from_numpy(sx.transform(monitor[FEATURES]).astype(np.float32)).to(DEVICE)
        vy = torch.from_numpy(sy.transform(monitor[['y_log10']]).astype(np.float32)).to(DEVICE)
    for _ in range(params['epochs']):
        model.train()
        total, count = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(xb), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite ANN loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(xb)
            count += len(xb)
        history.append(total / count)
        if monitor is not None:
            model.eval()
            with torch.no_grad():
                valid_history.append(float(nn.functional.mse_loss(model(vx), vy).item()))
    model.validation_history = valid_history  # Diagnostic only; never controls fitting.
    return model, sx, sy, history


def predict_log(bundle, frame):
    model, sx, sy, _ = bundle
    x = sx.transform(frame[FEATURES]).astype(np.float32)
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(x), 4096):
            batches.append(model(torch.from_numpy(x[start:start + 4096]).to(DEVICE))
                           .cpu().numpy())
    result = sy.inverse_transform(np.vstack(batches)).ravel()
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite prediction')
    return result


def inverse_log(y):
    with np.errstate(over='raise', invalid='raise'):
        result = np.maximum(np.power(10.0, np.asarray(y, dtype=float)) - EPS, 0)
    return result


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    # R2 is undefined for a single observation or a constant held-out target.
    return {'N': len(y), 'R2': float(r2_score(y, pred))
            if len(y) >= 2 and np.ptp(y) > 0 else np.nan,
            'RMSE': float(np.sqrt(mean_squared_error(y, pred))),
            'MAE': float(mean_absolute_error(y, pred))}


def tune(train, seed, folder):
    # Prefer the same group hierarchy as the outer evaluation.
    # With only one remaining study, test/sample grouping is the available fallback;
    # it does NOT estimate transfer to another study.
    candidates = list(dict.fromkeys([OUTER_GROUP, 'Sample', 'TestID']))
    inner_col = next((c for c in candidates if train[c].nunique() >= 2), None)
    if inner_col is None:
        raise ValueError('Not enough independent training groups for inner tuning.')
    splits = list(LeaveOneGroupOut().split(train, groups=train[inner_col]))
    print('Inner tuning:', inner_col, '| folds:', len(splits))

    def objective(trial):
        p = {'width': trial.suggest_categorical('width', [64, 128, 256, 384]),
             'depth': trial.suggest_int('depth', 2, 6),
             'dropout': trial.suggest_float('dropout', 0.0, 0.20),
             'activation': trial.suggest_categorical('activation', ['relu', 'gelu']),
             'lr': trial.suggest_float('lr', 3e-4, 3e-3, log=True),
             'weight_decay': trial.suggest_float('weight_decay', 1e-7, 5e-4, log=True),
             'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
             'epochs': trial.suggest_categorical('epochs', EPOCH_CHOICES)}
        scores = []
        for j, (itr, iva) in enumerate(splits):
            bundle = fit_model(train.iloc[itr], p, seed + j)
            pred = predict_log(bundle, train.iloc[iva])
            scores.append(np.sqrt(mean_squared_error(train.iloc[iva].y_log10, pred)))
            del bundle
        # Equal weight per independent group; optimization remains on log10 scale.
        return float(np.mean(scores))

    study = optuna.create_study(direction='minimize',
                               sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=N_TRIALS)
    study.trials_dataframe().to_csv(folder / 'optuna_trials.csv', index=False)
    optimization_plot(study, folder)
    return study.best_params, study.best_value, inner_col


def save_bundle(bundle, params, folder, metadata):
    model, sx, sy, history = bundle
    torch.save({'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'best_params': params, 'input_dim': len(FEATURES),
                'feature_cols': FEATURES, 'eps': EPS,
                'target_train_col': 'y_log10', 'target_raw_col': TARGET}, folder / 'ann_model.pth')
    joblib.dump(sx, folder / 'ann_x_scaler.joblib')
    joblib.dump(sy, folder / 'ann_y_scaler.joblib')
    (folder / 'ann_feature_cols.json').write_text(json.dumps(FEATURES, indent=2))
    (folder / 'ann_model_metadata.json').write_text(json.dumps(metadata, indent=2))
    pd.DataFrame({'epoch': np.arange(1, len(history) + 1),
                  'training_mse_scaled_log10': history}).to_csv(folder / 'learning_curve.csv', index=False)


def setup_style():
    sns.set_theme(style='darkgrid', context='talk', font='Times New Roman')
    plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix',
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150,
                         'savefig.dpi': FIGURE_DPI})


def finish_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    if SHOW_FIGURES:
        plt.show()
    plt.close()


def optimization_plot(study, folder):
    values = np.array([t.value for t in study.trials if t.value is not None
                       and np.isfinite(t.value)], dtype=float)
    if not len(values):
        return
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(1, len(values) + 1), values, '.', alpha=0.4, label='Trial objective')
    plt.plot(np.arange(1, len(values) + 1), np.minimum.accumulate(values), lw=2.5,
             label='Best inner grouped RMSE')
    plt.xlabel('Optuna trial')
    plt.ylabel('Mean inner-group RMSE (log10 strain)')
    plt.title('ANN optimization process')
    plt.legend()
    finish_figure(folder / 'ANN_Optimization_Process_Fig13Style.png')


def descriptive_scale_factor(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    positive = (y > 0) & (pred > 0)
    # Report exclusions: multiplicative error bands cannot represent zero values.
    sf = (float(np.exp(np.quantile(np.abs(np.log(pred[positive] / y[positive])), .95)))
          if positive.any() else None)
    return {'scale_factor': sf, 'positive_pairs': int(positive.sum()),
            'excluded_nonpositive_pairs': int((~positive).sum()),
            'interpretation': 'Descriptive 95th percentile of absolute log ratios on these '
                              'same plotted observations; not a calibrated prediction interval.'}


def scatter_figure(series, path, title, bands=False):
    plt.figure(figsize=(10, 7))
    all_y = np.concatenate([np.asarray(a, float) for a, b, label in series])
    all_p = np.concatenate([np.asarray(b, float) for a, b, label in series])
    for y, pred, label in series:
        plt.scatter(np.asarray(y) * 100, np.asarray(pred) * 100, s=25,
                    edgecolors='black', linewidths=.3, alpha=.6, label=label)
    limit = max(float(all_y.max()), float(all_p.max()), 1e-8) * 102
    line = np.linspace(0, limit, 300)
    plt.plot(line, line, color='darkgreen', lw=2, label='Ideal line y=x')
    info = descriptive_scale_factor(all_y, all_p)
    if bands and info['scale_factor'] is not None:
        sf = info['scale_factor']
        plt.fill_between(line, line / sf, line * sf, color='#FFE082', alpha=.35)
        plt.plot(line, line * sf, '--', color='#F57C00',
                 label=f'Descriptive 95% error band (SF={sf:.3f})')
        plt.plot(line, line / sf, '--', color='#F57C00')
    plt.xlim(0, limit)
    plt.ylim(0, limit)
    plt.xlabel(r'Observed cumulative strain, $\varepsilon_p$ (%)')
    plt.ylabel(r'Predicted cumulative strain, $\varepsilon_p$ (%)')
    plt.title(title)
    plt.legend(fontsize=11)
    finish_figure(path)
    return info


def comparison_outputs(train, train_pred, test, test_pred, folder):
    series = [(train[TARGET], train_pred, 'Training (fitted)'),
              (test[TARGET], test_pred, 'Outer held-out test')]
    scatter_figure(series, folder / 'ANN_Observed_vs_Predicted.png',
                   'ANN: fitted training and held-out test')
    band_info = {'combined': scatter_figure(series,
                 folder / 'ANN_Observed_vs_Predicted_95PB.png',
                 'ANN: training and held-out test', bands=True)}
    # Compatibility export: each outer fold has its own Train/Validation workbook.
    # Robust-scaled columns are provided for other models; the ANN uses its own
    # StandardScaler fitted only to this training fold.
    robust = RobustScaler().fit(train[FEATURES])
    pd.DataFrame({'center_(median)': robust.center_, 'scale_(IQR)': robust.scale_},
                 index=FEATURES).to_csv(folder / 'RobustScaler_center_IQR.csv')
    with pd.ExcelWriter(folder / 'Input_for_Training_FINAL.xlsx') as writer:
        for sheet, frame in [('Train', train), ('Validation', test)]:
            export = frame.copy().reset_index(drop=True)
            export[[c + '_scaled' for c in FEATURES]] = robust.transform(frame[FEATURES])
            export.to_excel(writer, sheet_name=sheet, index=False)
    # Original preprocessing RF baseline, now assessed on each intact outer group.
    baseline = RandomForestRegressor(n_estimators=600, random_state=SEED, n_jobs=-1)
    baseline.fit(train[FEATURES], train.y_log10)
    rf_pred = inverse_log(baseline.predict(test[FEATURES]))
    pd.DataFrame([metrics(test[TARGET], rf_pred)]).to_excel(
        folder / 'Baseline_RF_Metrics.xlsx', index=False)
    rows = []
    for name, frame, pred in [('Training', train, train_pred), ('Test', test, test_pred)]:
        band_info[name] = scatter_figure([(frame[TARGET], pred, name)],
                         folder / f'ANN_{name}_Observed_vs_Predicted_95PB.png',
                         f'ANN: {name}' + (' (fitted)' if name == 'Training' else ' (held out)'),
                         bands=True)
        rows.append({'Model': 'ANN', 'Split': name, **metrics(frame[TARGET], pred)})
        log_pred = np.log10(pred + EPS)
        rows.append({'Model': 'ANN_log10', 'Split': name,
                     **metrics(frame.y_log10, log_pred)})
        f = frame.copy()
        f['ANN_prediction'] = pred
        f['ANN_prediction_percent'] = pred * 100
        f.to_excel(folder / f'ANN_{name}_Predictions.xlsx', index=False)
        if 'Empirical_strain' in frame:
            emp = pd.to_numeric(frame.Empirical_strain, errors='coerce').to_numpy(float)
            ok = np.isfinite(emp)
            if ok.any():
                rows.append({'Model': 'Empirical', 'Split': name,
                             **metrics(frame[TARGET].to_numpy()[ok], emp[ok])})
                scatter_figure([(frame[TARGET].to_numpy()[ok], emp[ok], 'Empirical')],
                               folder / f'Empirical_{name}_Observed_vs_Predicted.png',
                               f'Empirical model: {name}')
    pd.DataFrame(rows).to_excel(folder / 'ANN_Performance_Metrics.xlsx', index=False)
    pd.DataFrame(rows).to_csv(folder / 'ANN_Performance_Metrics.csv', index=False)
    (folder / 'ANN_Descriptive_Error_Bands.json').write_text(json.dumps(band_info, indent=2))


def inner_learning_curves(train, params, group_col, seed, folder):
    """Diagnostic reruns of selected parameters, inside outer training only.
    Validation curves describe selected settings, not unbiased performance estimates.
    Fixed epochs prevent validation values from controlling these diagnostic reruns.
    """
    training, validation = [], []
    for j, (itr, iva) in enumerate(LeaveOneGroupOut().split(train, groups=train[group_col])):
        bundle = fit_model(train.iloc[itr], params, seed + j, monitor=train.iloc[iva])
        training.append(bundle[3])
        validation.append(bundle[0].validation_history)
        del bundle
    a, b = np.asarray(training), np.asarray(validation)
    epoch = np.arange(1, a.shape[1] + 1)
    curves = pd.DataFrame({'epoch': epoch, 'train_mean': a.mean(0), 'train_std': a.std(0),
                           'validation_mean': b.mean(0), 'validation_std': b.std(0)})
    curves.to_csv(folder / 'ANN_CV_Learning_Curve.csv', index=False)
    curves.to_excel(folder / 'ANN_CV_Learning_Curve.xlsx', index=False)
    plt.figure(figsize=(10, 6))
    for values, label in [(a, 'Inner training'), (b, 'Inner grouped validation')]:
        mean, sd = values.mean(0), values.std(0)
        plt.plot(epoch, mean, lw=2, label=label)
        plt.fill_between(epoch, np.maximum(mean - sd, 0), mean + sd, alpha=.18)
    plt.xlabel('Epoch')
    plt.ylabel('MSE (training-fold standardized log10 target)')
    plt.title('ANN: inner grouped learning curves (selected settings)')
    plt.legend(fontsize=12)
    finish_figure(folder / 'ANN_CV_Learning_Curve.png')


def shap_outputs(bundle, frame, folder):
    import shap
    rng = np.random.default_rng(SEED)
    bg_idx = rng.choice(len(frame), min(N_BACKGROUND, len(frame)), replace=False)
    ex_idx = rng.choice(len(frame), min(N_EXPLAIN, len(frame)), replace=False)
    background = frame.iloc[bg_idx][FEATURES].to_numpy(float)
    explained = frame.iloc[ex_idx][FEATURES].copy()

    def predict_percent(x):
        f = pd.DataFrame(np.asarray(x), columns=FEATURES)
        return inverse_log(predict_log(bundle, f)) * 100

    explainer = shap.KernelExplainer(predict_percent, background)
    # SHAP sampling is stochastic; fix NumPy seed as well as sample selection.
    np.random.seed(SEED)
    values = np.asarray(explainer.shap_values(explained.to_numpy(float), nsamples=SHAP_NSAMPLES))
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.shape != explained.shape:
        raise ValueError(f'Unexpected SHAP shape {values.shape}; expected {explained.shape}')
    pd.DataFrame(values, columns=FEATURES).to_excel(
        folder / 'ANN_SHAP_values_percent_output.xlsx', index=False)
    frame.iloc[ex_idx].to_excel(folder / 'ANN_SHAP_explained_rows.xlsx', index=False)
    frame.iloc[bg_idx].to_excel(folder / 'ANN_SHAP_background_rows.xlsx', index=False)
    shap.summary_plot(values, explained, show=False, plot_size=(10, 6))
    plt.xlabel('SHAP value: impact on cumulative strain (%)')
    plt.title('ANN deployment refit: SHAP summary')
    finish_figure(folder / 'ANN_SHAP_Beeswarm_Percent.png')
    importance = pd.DataFrame({'Feature': FEATURES,
                               'Mean_abs_SHAP_percent_strain': np.abs(values).mean(0)})
    total = importance.Mean_abs_SHAP_percent_strain.sum()
    importance['Relative_contribution_percent'] = (
        importance.Mean_abs_SHAP_percent_strain / total * 100 if total > 0 else 0.0)
    importance = importance.sort_values('Mean_abs_SHAP_percent_strain')
    importance.to_excel(folder / 'ANN_SHAP_feature_importance_percent.xlsx', index=False)
    for column, filename, xlabel in [
        ('Mean_abs_SHAP_percent_strain', 'ANN_SHAP_Bar_PercentStrain.png',
         'Mean absolute SHAP value (percentage points of strain)'),
        ('Relative_contribution_percent', 'ANN_SHAP_Normalized_Contribution_Percent.png',
         'Relative SHAP contribution (%)')]:
        plt.figure(figsize=(10, 6))
        plt.barh(importance.Feature, importance[column], color='dodgerblue', edgecolor='black')
        plt.xlabel(xlabel)
        plt.title('ANN deployment refit: SHAP feature importance')
        finish_figure(folder / filename)
    (folder / 'ANN_SHAP_metadata.json').write_text(json.dumps({
        'model': 'All-data deployment refit', 'output_units': 'percentage points of strain',
        'n_background': len(background), 'n_explained': len(explained),
        'expected_value': np.asarray(explainer.expected_value).tolist(),
        'interpretation': 'Descriptive model explanation; not held-out validation or causal effect.'}, indent=2))


def exploratory_outputs(df, folder):
    """Full-data descriptive plots only; never used to select predictors/hyperparameters."""
    folder.mkdir(exist_ok=True)
    d = df.copy()
    d['Cumulative_strain (%)'] = d[TARGET] * 100
    raw_features = FEATURES[:-1] + ['N_cycles']
    cols = raw_features + ['Cumulative_strain (%)']
    y = d['Cumulative_strain (%)'].to_numpy()
    plt.figure(figsize=(10, 6))
    sns.histplot(y, stat='density', bins=20, label='Histogram')
    pos = y[y > 0]
    if len(pos) > 10 and np.ptp(pos) > 0:
        shape, loc, scale = lognorm.fit(pos, floc=0)
        x = np.linspace(pos.min(), pos.max(), 1000)
        plt.plot(x, lognorm.pdf(x, shape, loc, scale), 'r-', label='Fitted lognormal PDF')
    plt.xlabel('Cumulative strain (%)')
    plt.legend()
    finish_figure(folder / 'Cumulative_Strain_Histogram_Lognormal.png')
    fig, axes = plt.subplots(3, 3, figsize=(20, 14))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(d[col], bins=20, stat='density', kde=d[col].nunique() > 1, ax=ax)
        ax.set_title(col)
        if col == 'N_cycles':
            ax.set_xlim(0, 50000)
    finish_figure(folder / 'Input_Output_Histograms.png')
    corr_cols = raw_features + ['log10_N_cycles', 'Cumulative_strain (%)']
    plt.figure(figsize=(15, 12))
    sns.heatmap(d[corr_cols].corr(), annot=True, fmt='.2f', cmap='viridis',
                annot_kws={'size': 10})
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(fontsize=11)
    finish_figure(folder / 'Correlation_Heatmap.png')
    grid = sns.PairGrid(d[cols], corner=True, diag_sharey=False, height=1.8)
    grid.map_lower(sns.scatterplot, s=8, linewidth=0, alpha=.4)
    grid.map_diag(sns.histplot, bins=12)
    for ax in grid.axes.ravel():
        if ax is not None:
            ax.tick_params(labelsize=8)
            ax.xaxis.label.set_size(9)
            ax.yaxis.label.set_size(9)
    finish_figure(folder / 'Corner_Plot.png')
    corrs = pd.DataFrame({
        'Pearson_r': d[raw_features].corrwith(d['Cumulative_strain (%)'], method='pearson'),
        'Spearman_rho': d[raw_features].corrwith(d['Cumulative_strain (%)'], method='spearman')})
    corrs.to_excel(folder / 'Correlation_with_target_percentage.xlsx')
    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    rf.fit(d[raw_features], d[TARGET])
    importance = pd.DataFrame({'Feature': raw_features, 'Importance': rf.feature_importances_})
    importance = importance.sort_values('Importance')
    importance.to_excel(folder / 'Random_Forest_Feature_Importance.xlsx', index=False)
    plt.figure(figsize=(10, 6))
    plt.barh(importance.Feature, importance.Importance)
    plt.xlabel('Impurity-based importance (descriptive)')
    finish_figure(folder / 'Random_Forest_Feature_Importance.png')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, col in zip(axes.ravel(), ['N_cycles', 'log10_N_cycles',
                                     'Cumulative_strain (%)', 'y_log10']):
        sns.histplot(d[col], bins=25, kde=d[col].nunique() > 1, ax=ax)
        ax.set_title(col)
        if col == 'N_cycles':
            ax.set_xlim(0, 50000)
    finish_figure(folder / 'Transformation_Plots.png')
    pd.DataFrame({'Variable': ['N_cycles', 'log10_N_cycles', TARGET, 'y_log10'],
                  'Skewness': [skew(d[c]) for c in ['N_cycles', 'log10_N_cycles', TARGET, 'y_log10']]}
                 ).to_excel(folder / 'Skewness_Summary.xlsx', index=False)
    d.to_excel(folder / 'Prepared_Unfiltered_Dataset.xlsx', index=False)


def main():
    if RUN_SHAP:
        # Check before launching a potentially long optimization run.
        import shap
    OUTPUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    df = load_data()
    if RUN_EDA:
        exploratory_outputs(df, OUTPUT / 'preprocessing')
    df.to_csv(OUTPUT / 'prepared_unfiltered_data.csv', index=False)
    outer = LeaveOneGroupOut()
    predictions = np.full(len(df), np.nan)
    fold_rows, empirical_rows = [], []
    for fold, (itr, ite) in enumerate(outer.split(df, groups=df[OUTER_GROUP]), 1):
        train, test = df.iloc[itr], df.iloc[ite]
        held = str(test[OUTER_GROUP].iloc[0])
        print(f'\nOUTER {fold}: holding out {OUTER_GROUP}={held}; '
              f'train={len(train)}, test={len(test)}')
        assert set(train.TestID).isdisjoint(set(test.TestID))
        folder = OUTPUT / f'fold_{fold:03d}'
        folder.mkdir(exist_ok=True)
        params, inner_score, inner_col = tune(train, SEED + fold * 1000, folder)
        bundle = fit_model(train, params, SEED + fold * 1000)
        pred = inverse_log(predict_log(bundle, test))
        predictions[ite] = pred
        train_pred = inverse_log(predict_log(bundle, train))
        comparison_outputs(train, train_pred, test, pred, folder)
        if RUN_FOLD_LEARNING_CURVES:
            inner_learning_curves(train, params, inner_col, SEED + fold * 1000, folder)
        row = {'fold': fold, 'held_out': held, **metrics(test[TARGET], pred)}
        fold_rows.append(row)
        print(row)
        save_bundle(bundle, params, folder,
                    {'outer_group': OUTER_GROUP, 'held_out': held,
                     'inner_group': inner_col, 'inner_mean_rmse_log10': inner_score,
                     'parameters': params, 'n_train': len(train), 'n_test': len(test)})
        if 'Empirical_strain' in test:
            emp = pd.to_numeric(test.Empirical_strain, errors='coerce').to_numpy(float)
            ok = np.isfinite(emp)
            if ok.any():
                empirical_rows.append({'fold': fold, 'held_out': held,
                                       **metrics(test[TARGET].to_numpy()[ok], emp[ok])})
        del bundle
    if not np.isfinite(predictions).all():
        raise RuntimeError('Incomplete outer predictions')
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUTPUT / 'outer_fold_metrics.csv', index=False)
    df['ANN_outer_prediction'] = predictions
    df.to_csv(OUTPUT / 'outer_predictions.csv', index=False)
    df.to_excel(OUTPUT / 'ANN_Outer_Predictions.xlsx', index=False)
    scatter_figure([(df[TARGET], predictions, 'Outer held-out predictions')],
                   OUTPUT / 'ANN_Observed_vs_Predicted.png', 'ANN: grouped held-out evaluation')
    pooled_band = scatter_figure([(df[TARGET], predictions, 'Outer held-out predictions')],
                   OUTPUT / 'ANN_Observed_vs_Predicted_95PB.png',
                   'ANN: grouped held-out evaluation', bands=True)
    (OUTPUT / 'ANN_Descriptive_Error_Bands.json').write_text(json.dumps(pooled_band, indent=2))
    folds.to_excel(OUTPUT / 'ANN_Outer_Fold_Metrics.xlsx', index=False)
    if empirical_rows:
        pd.DataFrame(empirical_rows).to_csv(OUTPUT / 'empirical_fold_metrics.csv', index=False)
    summary = {'outer_group': OUTER_GROUP, 'n_groups': len(folds),
               'pooled_outer_metrics': metrics(df[TARGET], predictions),
               'macro_group_metrics': folds[['R2', 'RMSE', 'MAE']].mean().to_dict(),
               'r2_defined_groups': int(folds.R2.notna().sum()),
               'note': 'Pooled metrics weight rows; macro metrics weight groups equally. '
                       'These are outer held-out predictions, not refit training scores.'}
    (OUTPUT / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2))
    print('\n', summary)
    plt.figure(figsize=(7, 6))
    plt.scatter(df[TARGET] * 100, predictions * 100, s=12, alpha=0.5)
    lim = max(df[TARGET].max(), predictions.max()) * 100
    plt.plot([0, lim], [0, lim], 'k--')
    plt.xlabel('Observed cumulative strain (%)')
    plt.ylabel('Outer held-out ANN prediction (%)')
    plt.tight_layout()
    plt.savefig(OUTPUT / 'outer_observed_vs_predicted.png', dpi=300)
    plt.close()
    # The exported bands are descriptive residual bands, not calibrated intervals.
    if SAVE_DEPLOYMENT_MODEL:
        folder = OUTPUT / 'deployment_refit'
        folder.mkdir(exist_ok=True)
        params, score, inner_col = tune(df, SEED, folder)
        bundle = fit_model(df, params, SEED)
        final_pred = inverse_log(predict_log(bundle, df))
        final_metrics = metrics(df[TARGET], final_pred)
        final_frame = df.copy()
        final_frame['ANN_deployment_fitted_prediction'] = final_pred
        final_frame.to_excel(folder / 'ANN_Deployment_Fitted_Predictions.xlsx', index=False)
        scatter_figure([(df[TARGET], final_pred, 'All-data fitted predictions')],
                       folder / 'ANN_Training_Observed_vs_Predicted.png',
                       'Deployment refit: apparent training performance', bands=True)
        inner_learning_curves(df, params, inner_col, SEED, folder)
        save_bundle(bundle, params, folder,
                    {'model_type': 'ANN', 'features': FEATURES,
                     'best_hyperparameters': params, 'final_epochs': params['epochs'],
                     'input_dimension': len(FEATURES), 'eps': EPS,
                     'training_metrics_apparent': final_metrics,
                     'grouped_evaluation_summary': summary,
                     'purpose': 'All-data deployment refit; has no independent test score',
                     'inner_group': inner_col, 'selection_rmse_log10': score,
                     'parameters': params})
        if RUN_SHAP:
            shap_outputs(bundle, df, folder)
    elif RUN_SHAP:
        raise ValueError('RUN_SHAP requires SAVE_DEPLOYMENT_MODEL=True in this version.')
    manifest = sorted(str(f.relative_to(OUTPUT)) for f in OUTPUT.rglob('*') if f.is_file())
    (OUTPUT / 'output_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Results saved to:', OUTPUT.resolve())


if __name__ == '__main__':
    main()
