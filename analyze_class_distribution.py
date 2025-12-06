import matplotlib.pyplot as plt  # type: ignore
import numpy as np
import pandas as pd
import seaborn as sns  # type: ignore

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (15, 10)


def load_labels(file_path):
    """Load labels from file"""
    labels = pd.read_csv(file_path, header=None)
    labels = labels.values.ravel()
    labels = labels.astype(int)
    return labels


# Load all label files
label1 = load_labels("classification/TrainLabel1.txt")
label2 = load_labels("classification/TrainLabel2.txt")
label3 = load_labels("classification/TrainLabel3.txt")
label4 = load_labels("classification/TrainLabel4.txt")

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(
    "Class Distribution Analysis for All Datasets", fontsize=16, fontweight="bold"
)

# Dataset 1
ax1 = axes[0, 0]
unique1, counts1 = np.unique(label1, return_counts=True)
percentages1 = (counts1 / len(label1)) * 100

bars1 = ax1.bar(
    unique1.astype(str), counts1, color="steelblue", alpha=0.7, edgecolor="black"
)
ax1.set_title(
    "Dataset 1: Class Distribution\n(5 classes, 150 samples)",
    fontsize=12,
    fontweight="bold",
)
ax1.set_xlabel("Class Label", fontsize=10)
ax1.set_ylabel("Number of Samples", fontsize=10)
ax1.grid(axis="y", alpha=0.3)

# Add percentage labels on bars
for i, (bar, count, pct) in enumerate(zip(bars1, counts1, percentages1)):
    height = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{count}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=9,
    )

# Add imbalance indicator
imbalance_ratio1 = counts1.max() / counts1.min()
ax1.text(
    0.02,
    0.98,
    f"Imbalance Ratio: {imbalance_ratio1:.2f}",
    transform=ax1.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
)

# Dataset 2
ax2 = axes[0, 1]
unique2, counts2 = np.unique(label2, return_counts=True)
percentages2 = (counts2 / len(label2)) * 100

bars2 = ax2.bar(
    unique2.astype(str), counts2, color="forestgreen", alpha=0.7, edgecolor="black"
)
ax2.set_title(
    "Dataset 2: Class Distribution\n(11 classes, 100 samples)",
    fontsize=12,
    fontweight="bold",
)
ax2.set_xlabel("Class Label", fontsize=10)
ax2.set_ylabel("Number of Samples", fontsize=10)
ax2.grid(axis="y", alpha=0.3)

# Add percentage labels on bars
for i, (bar, count, pct) in enumerate(zip(bars2, counts2, percentages2)):
    height = bar.get_height()
    ax2.text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{count}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8,
    )

# Add imbalance indicator
imbalance_ratio2 = counts2.max() / counts2.min()
ax2.text(
    0.02,
    0.98,
    f"Imbalance Ratio: {imbalance_ratio2:.2f}",
    transform=ax2.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5),
)

# Dataset 3
ax3 = axes[1, 0]
unique3, counts3 = np.unique(label3, return_counts=True)
percentages3 = (counts3 / len(label3)) * 100

bars3 = ax3.bar(
    unique3.astype(str), counts3, color="coral", alpha=0.7, edgecolor="black"
)
ax3.set_title(
    "Dataset 3: Class Distribution\n(9 classes, 2547 samples)",
    fontsize=12,
    fontweight="bold",
)
ax3.set_xlabel("Class Label", fontsize=10)
ax3.set_ylabel("Number of Samples", fontsize=10)
ax3.grid(axis="y", alpha=0.3)

# Add percentage labels on bars
for i, (bar, count, pct) in enumerate(zip(bars3, counts3, percentages3)):
    height = bar.get_height()
    ax3.text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{count}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=9,
    )

# Add imbalance indicator
imbalance_ratio3 = counts3.max() / counts3.min()
ax3.text(
    0.02,
    0.98,
    f"Imbalance Ratio: {imbalance_ratio3:.2f}",
    transform=ax3.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="lightcoral", alpha=0.5),
)

# Dataset 4
ax4 = axes[1, 1]
unique4, counts4 = np.unique(label4, return_counts=True)
percentages4 = (counts4 / len(label4)) * 100

bars4 = ax4.bar(
    unique4.astype(str), counts4, color="mediumpurple", alpha=0.7, edgecolor="black"
)
ax4.set_title(
    "Dataset 4: Class Distribution\n(6 classes, 1119 samples)",
    fontsize=12,
    fontweight="bold",
)
ax4.set_xlabel("Class Label", fontsize=10)
ax4.set_ylabel("Number of Samples", fontsize=10)
ax4.grid(axis="y", alpha=0.3)

# Add percentage labels on bars
for i, (bar, count, pct) in enumerate(zip(bars4, counts4, percentages4)):
    height = bar.get_height()
    ax4.text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{count}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=9,
    )

# Add imbalance indicator
imbalance_ratio4 = counts4.max() / counts4.min()
ax4.text(
    0.02,
    0.98,
    f"Imbalance Ratio: {imbalance_ratio4:.2f}",
    transform=ax4.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="plum", alpha=0.5),
)

plt.tight_layout()
plt.savefig(
    "classification/class_distribution_analysis.png", dpi=300, bbox_inches="tight"
)
print(
    "Class distribution plot saved to: classification/class_distribution_analysis.png"
)

# Print detailed statistics
print("\n" + "=" * 80)
print("DETAILED CLASS DISTRIBUTION STATISTICS")
print("=" * 80)

datasets = [
    ("Dataset 1", label1, unique1, counts1),
    ("Dataset 2", label2, unique2, counts2),
    ("Dataset 3", label3, unique3, counts3),
    ("Dataset 4", label4, unique4, counts4),
]

for name, labels, unique, counts in datasets:
    print(f"\n{name}:")
    print("-" * 60)
    print(f"Total samples: {len(labels)}")
    print(f"Number of classes: {len(unique)}")
    print(f"Class labels: {unique.tolist()}")
    print(f"\nClass distribution:")
    percentages = (counts / len(labels)) * 100
    for cls, count, pct in zip(unique, counts, percentages):
        print(f"  Class {cls}: {count:4d} samples ({pct:6.2f}%)")

    # Calculate imbalance metrics
    imbalance_ratio = counts.max() / counts.min()
    std_dev = np.std(counts)
    cv = (std_dev / np.mean(counts)) * 100  # Coefficient of variation

    print(f"\nImbalance metrics:")
    print(f"  Imbalance ratio (max/min): {imbalance_ratio:.2f}")
    print(f"  Standard deviation: {std_dev:.2f}")
    print(f"  Coefficient of variation: {cv:.2f}%")

    # Recommendations
    if imbalance_ratio > 10:
        print(f"HIGHLY IMBALANCED - Consider using class_weight='balanced' or SMOTE")
    elif imbalance_ratio > 3:
        print(f"MODERATELY IMBALANCED - Consider using class_weight='balanced'")
    else:
        print(f"RELATIVELY BALANCED - Standard approaches should work well")
