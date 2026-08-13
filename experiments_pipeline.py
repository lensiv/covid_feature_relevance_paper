import pandas as pd
import numpy as np

from missforest import MissForest

import optuna

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve, auc, precision_recall_curve, make_scorer)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.svm import SVC
import xgboost as xgb

import matplotlib.pyplot as plt
import seaborn as sns

import json
import os
import time

RANDOM_SEED = 265
torch.manual_seed(RANDOM_SEED)


def load_dataset(filepath, target_col="Target"):
    print(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    return X, y


def impute_and_scale(X_train, X_val):
    original_columns = X_train.columns.tolist()

    if X_train.isnull().sum().sum() == 0 and X_val.isnull().sum().sum() == 0:
        scaler = StandardScaler().set_output(transform="pandas")
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        return X_train, X_val

    categorical = [col for col in X_train.columns if X_train[col].nunique() < 10]

    mf = MissForest(
        clf=RandomForestClassifier(n_jobs=-1, n_estimators=50, random_state=RANDOM_SEED),
        rgr=RandomForestRegressor(n_jobs=-1, n_estimators=50, random_state=RANDOM_SEED),
        categorical=categorical,
        verbose=True)

    mf.fit(X_train)

    if X_train.isnull().any().any():
        X_train_imp_array = mf.transform(X_train)
    else:
        X_train_imp_array = X_train.copy()

    if X_val.isnull().any().any():
        X_val_imp_array = mf.transform(X_val)
    else:
        X_val_imp_array = X_val.copy()

    # put columns in original order
    X_train_imp = X_train_imp_array[original_columns]
    X_val_imp = X_val_imp_array[original_columns]

    scaler = StandardScaler().set_output(transform="pandas")
    X_train_imp = scaler.fit_transform(X_train_imp)
    X_val_imp = scaler.transform(X_val_imp)

    return X_train_imp, X_val_imp


def get_model(model_name, params, num_classes):
    if model_name.lower() == 'svm':
        return SVC(
            **params,
            probability=True,
            class_weight='balanced',
            random_state=RANDOM_SEED,
            kernel='rbf'
        )

    elif model_name.lower() == 'xgboost':
        objective = 'binary:logistic' if num_classes == 2 else 'multi:softprob'
        eval_metric = 'logloss' if num_classes == 2 else 'mlogloss'

        return xgb.XGBClassifier(
            **params,
            random_state=RANDOM_SEED,
            objective=objective,
            n_jobs=-1,
            eval_metric=eval_metric
        )

    else:
        raise ValueError(f"Model '{model_name}' is not supported.")


class MLP(nn.Module):
    def __init__(self, input_dim, hidden1=128, hidden2=64, drop1=0.5, drop2=0.3, num_classes=3):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.drop1 = nn.Dropout(drop1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.drop2 = nn.Dropout(drop2)
        self.out = nn.Linear(hidden2, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.drop1(x)
        x = F.relu(self.fc2(x))
        x = self.drop2(x)
        return self.out(x)

    def fit(self, X, y=None):
        # dummy method for permutation_importance
        return self


def train_and_predict_pytorch(X_train, y_train, X_val, params, input_dim, num_classes, tune=False):

    X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
    X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)

    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    dataloader = DataLoader(dataset, batch_size=params.get('batch_size', 32), shuffle=True)

    model = MLP(
        input_dim=input_dim,
        hidden1=params.get('hidden1', 128),
        hidden2=params.get('hidden2', 64),
        drop1=params.get('drop1', 0.5),
        drop2=params.get('drop2', 0.3),
        num_classes=num_classes
    )

    # balanced class weights
    classes = np.unique(y_train_tensor.cpu().numpy())
    c_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    c_weights = torch.tensor(c_weights, dtype=torch.float32)

    criterion = nn.CrossEntropyLoss(weight=c_weights)
    optimizer = optim.Adam(model.parameters(), lr=params.get('lr', 0.001))
    epochs = params.get('epochs', 20)

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        correct_preds = 0
        total_samples = 0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_X.size(0)
            preds = outputs.argmax(dim=1)
            correct_preds += (preds == batch_y).sum().item()
            total_samples += batch_y.size(0)

        epoch_loss = running_loss / total_samples
        epoch_acc = correct_preds / total_samples

        # print progress if not tuning hyperparameters
        if not tune:
            print(
                f"   Epoch [{epoch + 1}/{epochs}] -> Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc * 100:.2f}%")

    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_tensor)
        _, predicted_classes = torch.max(val_outputs, 1)

    return predicted_classes.numpy(), model


def get_score(X_train, y_train, X_val, y_val, model_name, params, input_dim=None, num_classes=None):
    if model_name == 'mlp':
        preds, _ = train_and_predict_pytorch(X_train, y_train, X_val, params, input_dim, num_classes, True)
    else:
        model = get_model(model_name, params, num_classes)
        if model_name == 'xgboost':
            sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)
        preds = model.predict(X_val)

    avg_type = 'binary' if num_classes == 2 else 'macro'
    return f1_score(y_val, preds, average=avg_type)


def tune_hyperparameters(X, y, model_name, n_trials=100):
    print(f"Starting Optuna tuning for {model_name.upper()}...")

    input_dim = X.shape[1]
    num_classes = len(np.unique(y))

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    X_train_imp, X_val_imp = impute_and_scale(X_train, X_val)

    def objective(trial):
        if model_name == 'svm':
            params = {'C': trial.suggest_float('C', 1e-3, 1e2, log=True),
                      'gamma': trial.suggest_float('gamma', 1e-3, 1e1, log=True)}
        elif model_name == 'mlp':
            params = {'hidden1': trial.suggest_categorical('hidden1', [32, 64, 128, 256]),
                      'hidden2': trial.suggest_categorical('hidden2', [16, 32, 64, 128]),
                      'drop1': trial.suggest_float('drop1', 0.1, 0.6),
                      'drop2': trial.suggest_float('drop2', 0.1, 0.6),
                      'lr': trial.suggest_float('lr', 1e-4, 1, log=True),
                      'epochs': trial.suggest_int('epochs', 5, 50),
                      'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64])}
        elif model_name == 'xgboost':
            params = {'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                      'max_depth': trial.suggest_int('max_depth', 5, 20),
                      'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.5, log=True)}

        f1 = get_score(X_train_imp, y_train, X_val_imp, y_val, model_name, params, input_dim, num_classes)

        return f1

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials)

    print(f"Optimization complete. Best Macro F1: {study.best_value:.4f}")
    return study.best_params


def get_probabilities(model, X_val, model_name):
    if model_name == 'mlp':
        model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X_val.values, dtype=torch.float32)
            outputs = model(X_tensor)
            probs = F.softmax(outputs, dim=1).numpy()
        return probs
    else:
        return model.predict_proba(X_val)


def bootstrap_ci(data, n_iterations=1000, ci=95):
    # calculates bootstrap confidence intervals
    np.random.seed(RANDOM_SEED)
    bootstrapped_means = []
    for _ in range(n_iterations):
        sample = np.random.choice(data, size=len(data), replace=True)
        bootstrapped_means.append(np.mean(sample))

    alpha = (100 - ci) / 2.0
    lower = np.percentile(bootstrapped_means, alpha)
    upper = np.percentile(bootstrapped_means, 100 - alpha)
    return lower, upper


def evaluate_model(X, y, model_name, best_params, dataset_name, results_filepath="all_experiment_results.csv"):
    print(f"Evaluating {model_name.upper()} on '{dataset_name}'.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    num_classes = len(np.unique(y))
    input_dim = X.shape[1]

    metrics = {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'roc_auc': [], 'pr_auc': []}
    class_metrics = {f'class_{c}': {'prec': [], 'rec': [], 'f1': [], 'roc_auc': [], 'pr_auc': []}
                     for c in range(num_classes)}
    all_y_true, all_y_pred, all_y_prob = [], [], []
    fold_importances = []   #for permutation importance

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
        print(f"\n[Fold {fold}/5] Starting")

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        X_train_imp, X_val_imp = impute_and_scale(X_train, X_val)

        if model_name == 'mlp':
            _, model = train_and_predict_pytorch(X_train_imp, y_train, X_val_imp, best_params, input_dim, num_classes)
        else:
            model = get_model(model_name, best_params, num_classes)
            if model_name.lower() == 'xgboost':
                sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
                model.fit(X_train_imp, y_train, sample_weight=sample_weights)
            else:
                model.fit(X_train_imp, y_train)

        avg_type = 'binary' if num_classes == 2 else 'macro'

        # Permutation Importance on the validation set
        if model_name.lower() == 'mlp':
            def custom_scorer(estimator, X_eval, y_eval):
                estimator.eval()
                if isinstance(X_eval, pd.DataFrame) or isinstance(X_eval, pd.Series):
                    X_eval = X_eval.values
                X_tensor = torch.tensor(X_eval, dtype=torch.float32)
                with torch.no_grad():
                    outputs = estimator(X_tensor)
                    preds = outputs.argmax(dim=1).numpy()
                return f1_score(y_eval, preds, average=avg_type)
            perm_res = permutation_importance(model, X_val_imp, y_val, n_repeats=5, random_state=RANDOM_SEED, n_jobs=1, scoring=custom_scorer)
        else:
            scorer = make_scorer(f1_score, average=avg_type)
            perm_res = permutation_importance(model, X_val_imp, y_val, n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1, scoring=scorer)
        fold_importances.append(perm_res.importances_mean)

        # calculate evaluation metrics
        y_prob = get_probabilities(model, X_val_imp, model_name)
        y_pred = np.argmax(y_prob, axis=1)

        all_y_true.extend(y_val)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

        metrics['acc'].append(accuracy_score(y_val, y_pred))
        metrics['prec'].append(precision_score(y_val, y_pred, average=avg_type, zero_division=0))
        metrics['rec'].append(recall_score(y_val, y_pred, average=avg_type, zero_division=0))
        metrics['f1'].append(f1_score(y_val, y_pred, average=avg_type, zero_division=0))

        if num_classes == 2:
            metrics['roc_auc'].append(roc_auc_score(y_val, y_prob[:, 1]))
            metrics['pr_auc'].append(average_precision_score(y_val, y_prob[:, 1]))
        else:
            metrics['roc_auc'].append(roc_auc_score(y_val, y_prob, multi_class='ovr', average='macro'))
            y_val_bin = label_binarize(y_val, classes=np.arange(num_classes))
            metrics['pr_auc'].append(average_precision_score(y_val_bin, y_prob, average='macro'))

        print(f"[Fold {fold}/5] Score -> Accuracy: {metrics['acc'][-1]:.4f} | Macro F1: {metrics['f1'][-1]:.4f}")

        prec_arr = precision_score(y_val, y_pred, average=None, zero_division=0)
        rec_arr = recall_score(y_val, y_pred, average=None, zero_division=0)
        f1_arr = f1_score(y_val, y_pred, average=None, zero_division=0)

        y_val_bin = label_binarize(y_val, classes=np.arange(num_classes))
        if num_classes == 2:
            y_val_bin = np.hstack((1 - y_val_bin, y_val_bin))

        for c in range(num_classes):
            class_metrics[f'class_{c}']['prec'].append(prec_arr[c])
            class_metrics[f'class_{c}']['rec'].append(rec_arr[c])
            class_metrics[f'class_{c}']['f1'].append(f1_arr[c])

            c_roc = roc_auc_score(y_val_bin[:, c], y_prob[:, c])
            c_pr = average_precision_score(y_val_bin[:, c], y_prob[:, c])
            class_metrics[f'class_{c}']['roc_auc'].append(c_roc)
            class_metrics[f'class_{c}']['pr_auc'].append(c_pr)

    final_results = []

    # export results
    def add_row(metric_label, values):
        mean_val = np.mean(values)
        std_val = np.std(values)
        ci_lower, ci_upper = bootstrap_ci(values)
        final_results.append({
            'Model': model_name.upper(),
            'Dataset': dataset_name,
            'Metric': metric_label,
            'Mean': mean_val,
            'Std': std_val,
            '95%_CI_Lower': ci_lower,
            '95%_CI_Upper': ci_upper
        })

    # process overall metrics
    for metric_name, values in metrics.items():
        add_row(f"Overall_{metric_name.upper()}", values)

    # process per-class metrics
    for c_name, c_dict in class_metrics.items():
        for metric_name, values in c_dict.items():
            add_row(f"{c_name}_{metric_name.upper()}", values)

    results_df = pd.DataFrame(final_results)
    file_exists = os.path.isfile(results_filepath)
    results_df.to_csv(results_filepath, mode='a', header=not file_exists, index=False)

    # export PI results ---
    avg_importances = np.mean(fold_importances, axis=0)
    full_ranking_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': avg_importances,
    })
    full_ranking_df['Rank'] = full_ranking_df['Importance'].rank(ascending=False).astype(int)
    full_ranking_df = full_ranking_df.sort_values(by='Rank')
    print("\nPermutation Importance:")
    print(full_ranking_df.head())
    export_ranking(model_name, dataset_name, full_ranking_df, "permutation_ranking.csv", score_col="Importance")

    return np.array(all_y_true), np.array(all_y_pred), np.array(all_y_prob)


def plot_evaluation_metrics(y_true, y_pred, y_prob, classes, model_name, dataset_name="dataset"):
    num_classes = len(classes)
    y_true_bin = label_binarize(y_true, classes=classes)

    if num_classes == 2:
        y_true_bin = np.hstack((1 - y_true_bin, y_true_bin))

    # plot confusion matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, cbar=False)

    plt.xlabel('Predicted Label', fontweight='bold')
    plt.ylabel('True Label', fontweight='bold')
    plt.title(f'Confusion Matrix - {model_name.upper()} ({dataset_name})')
    plt.tight_layout()

    cm_filename = f'{model_name}_{dataset_name}_cm.png'
    plt.savefig(cm_filename)
    print(f"Saved Confusion Matrix to {cm_filename}")
    plt.show()

    # plot roc curve
    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'Class {classes[i]} (AUC = {roc_auc_val:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name.upper()} ({dataset_name})')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    roc_filename = f'{model_name}_{dataset_name}_roc.png'
    plt.savefig(roc_filename)
    print(f"Saved ROC curve to {roc_filename}")
    plt.show()

    # plot pr curve
    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        pr_auc_val = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        plt.plot(recall, precision, lw=2, label=f'Class {classes[i]} ({pr_auc_val:.3f})')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name.upper()} ({dataset_name})')
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    pr_filename = f'{model_name}_{dataset_name}_pr.png'
    plt.savefig(pr_filename)
    print(f"Saved PR curve to {pr_filename}")
    plt.show()


def ig_ranking(X, y, filepath):
    info_gain = mutual_info_classif(X, y, random_state=RANDOM_SEED)

    full_ranking_df = pd.DataFrame({
        'Feature': X.columns,
        'Information_Gain': info_gain,
    })

    full_ranking_df['Rank'] = full_ranking_df['Information_Gain'].rank(ascending=False).astype(int)
    full_ranking_df = full_ranking_df.sort_values(by='Rank')

    export_ranking("IG", filepath, full_ranking_df, "ig_ranking.csv", score_col="Information_Gain")

    return full_ranking_df


def rfe_ranking(X, y, filepath):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=RANDOM_SEED)
    rfe = RFE(estimator=model, n_features_to_select=1, step=1)
    rfe_res = rfe.fit(X_scaled, y)

    full_ranking_df = pd.DataFrame({
        'Feature': X.columns,
        'Rank': rfe_res.ranking_,
    })

    full_ranking_df = full_ranking_df.sort_values(by='Rank')

    export_ranking("RFE", filepath, full_ranking_df, "rfe_ranking.csv")

    return full_ranking_df


def export_ranking(method_name, data_path, ranking_df, output_filename, score_col=None):
    dataset_name = os.path.basename(data_path)

    rankings_list = []
    for _, row in ranking_df.iterrows():
        feature_dict = {
            "Rank": int(row['Rank']),
            "Feature": str(row['Feature'])
        }

        if score_col and score_col in ranking_df.columns:
            feature_dict[score_col] = float(row[score_col])

        rankings_list.append(feature_dict)

    row_data = {
        "Model": method_name.upper(),
        "Dataset": dataset_name,
        "Rankings": json.dumps(rankings_list)
    }

    df_export = pd.DataFrame([row_data])
    file_exists = os.path.isfile(output_filename)

    df_export.to_csv(output_filename, mode='a', index=False, header=not file_exists)


def run_complete_pipeline(filepath, model_name, n_trials=200, target_col="Target"):
    start_time = time.time()

    dataset_name = os.path.basename(filepath)

    print("=" * 50)
    print(f"STARTING PIPELINE FOR: {model_name.upper()}")
    print(f"Dataset: {dataset_name}")
    print("=" * 50)

    X, y = load_dataset(filepath, target_col)

    best_params = tune_hyperparameters(X, y, model_name, n_trials=n_trials)
    print(best_params)

    unique_classes = np.unique(y)

    if len(unique_classes) == 2:
        y_true, y_pred, y_prob = evaluate_model(X, y, model_name, best_params, dataset_name, "all_experiment_results_bin.csv")
    else:
        y_true, y_pred, y_prob = evaluate_model(X, y, model_name, best_params, dataset_name, "all_experiment_results_multi.csv")

    plot_evaluation_metrics(y_true, y_pred, y_prob, unique_classes, model_name, dataset_name)

    print("\nFEATURE RANKING")
    print("=" * 50)
    X_imp, _ = impute_and_scale(X, X)

    print("\nIG:")
    ig_df = ig_ranking(X_imp, y, filepath)
    print(ig_df.head())
    print("\nRFE:")
    rfe_df = rfe_ranking(X_imp, y, filepath)
    print(rfe_df.head())

    print("Finished successfully.")
    print(f"\n--- Execution Time: {time.time() - start_time:.2f} seconds ---\n")


if __name__ == "__main__":
    run_complete_pipeline("dataset.csv", "xgboost")
