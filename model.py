import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)

OUT = "outputs"
sns.set_theme(style="whitegrid")


def engineer_features(df):
    df = df.copy()
    df["radius_texture_ratio"] = df["mean radius"] / (df["mean texture"] + 1e-9)
    df["area_smoothness"] = df["mean area"] * df["mean smoothness"]
    df["compactness_concavity"] = df["mean compactness"] * df["mean concavity"]
    return df


def split(df):
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_and_evaluate(df):
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = split(df)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "Random Forest":       (RandomForestClassifier(n_estimators=200, max_depth=6,
                                random_state=42, class_weight="balanced"), False),
    }

    results = {}
    for name, (model, use_scaled) in models.items():
        X_tr = X_train_sc if use_scaled else X_train
        X_te = X_test_sc  if use_scaled else X_test
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]
        cv = cross_val_score(model, X_tr, y_train, cv=5, scoring="roc_auc")
        results[name] = {"model": model, "y_pred": y_pred, "y_prob": y_prob}
        print(f"\n--- {name} ---")
        print(f"CV AUC (5-fold): {cv.mean():.4f} +/- {cv.std():.4f}")
        print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

    _plot_confusion_matrices(results, y_test)
    _plot_roc_curves(results, y_test)
    _plot_feature_importance(results["Random Forest"]["model"], X_train.columns)


def _plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Malignant", "Benign"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    plt.tight_layout()
    path = os.path.join(OUT, "05_confusion_matrices.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_roc_curves(results, y_test):
    plt.figure(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        auc = roc_auc_score(y_test, res["y_prob"])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(OUT, "06_roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_feature_importance(model, feature_names):
    importances = (pd.Series(model.feature_importances_, index=feature_names)
                     .nlargest(15).sort_values())
    plt.figure(figsize=(8, 7))
    importances.plot(kind="barh", color=sns.color_palette("muted")[0])
    plt.title("Random Forest — Top 15 Feature Importances", fontsize=13, fontweight="bold")
    plt.xlabel("Importance")
    plt.tight_layout()
    path = os.path.join(OUT, "07_feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")