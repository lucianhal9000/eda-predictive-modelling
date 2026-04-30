import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUT = "outputs"
sns.set_theme(style="whitegrid", palette="muted")
LABELS = {0: "Malignant", 1: "Benign"}


def _save(name):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def class_distribution(df):
    counts = df["target"].value_counts().rename(index=LABELS)
    plt.figure(figsize=(6, 5))
    ax = counts.plot(kind="bar", color=sns.color_palette("Set2")[:2], edgecolor="white")
    ax.set_title("Class Distribution: Malignant vs Benign", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                int(bar.get_height()), ha="center", fontsize=12)
    _save("01_class_distribution.png")


def feature_distributions(df):
    key_features = ["mean radius", "mean texture", "mean perimeter",
                    "mean area", "mean smoothness", "mean compactness"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Key Feature Distributions by Class", fontsize=14, fontweight="bold")
    for ax, feat in zip(axes.flat, key_features):
        for label, name in LABELS.items():
            ax.hist(df[df["target"] == label][feat], bins=25,
                    alpha=0.6, label=name, density=True)
        ax.set_title(feat, fontsize=10)
        ax.legend(fontsize=8)
    _save("02_feature_distributions.png")


def correlation_heatmap(df):
    top_cols = (df.drop(columns=["target"])
                  .corrwith(df["target"]).abs()
                  .nlargest(12).index.tolist()) + ["target"]
    corr = df[top_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, square=True, annot_kws={"size": 8})
    plt.title("Correlation Heatmap (Top 12 Features + Target)", fontsize=14, fontweight="bold")
    _save("03_correlation_heatmap.png")


def boxplots_by_class(df):
    top_features = (df.drop(columns=["target"])
                      .corrwith(df["target"]).abs()
                      .nlargest(6).index.tolist())
    plot_df = df[top_features + ["target"]].copy()
    plot_df["Class"] = plot_df["target"].map(LABELS)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Top Correlated Features — Boxplot by Class", fontsize=14, fontweight="bold")
    for ax, feat in zip(axes.flat, top_features):
        sns.boxplot(data=plot_df, x="Class", y=feat, hue="Class",
                    ax=ax, palette="Set2", legend=False)
        ax.set_title(feat, fontsize=9)
        ax.set_xlabel("")
    _save("04_boxplots_by_class.png")


def run_eda(df):
    print("Generating visualisations:")
    class_distribution(df)
    feature_distributions(df)
    correlation_heatmap(df)
    boxplots_by_class(df)
    print("EDA complete.")