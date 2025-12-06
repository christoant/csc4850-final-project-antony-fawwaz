import os
import sys
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# Prevent pandas from printing large datasets
pd.set_option("display.max_rows", 10)
pd.set_option("display.max_columns", 10)
pd.set_option("display.width", 80)
pd.set_option("display.max_colwidth", 50)
pd.set_option("display.expand_frame_repr", False)
pd.set_option("mode.chained_assignment", None)  # Suppress SettingWithCopyWarning


def load_and_clean(file_path):
    try:
        # Read data - try tab separator first, fall back to whitespace if needed
        # Some files use tabs, others use spaces
        try:
            raw_data = pd.read_csv(file_path, sep="\t", header=None, engine="python")
            # Check if we got multiple columns (tab separator worked)
            if raw_data.shape[1] == 1:
                # Tab separator didn't work, try whitespace
                raw_data = pd.read_csv(
                    file_path, sep=r"\s+", header=None, engine="python"
                )
        except Exception:
            # Fallback to whitespace separator
            raw_data = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")

        # First, replace the missing value marker as string (before type conversion)
        # This ensures we catch it even if pandas hasn't converted it yet
        raw_data.replace("1.00000000000000e+99", np.nan, inplace=True)

        # Convert all columns to numeric, coercing errors to NaN
        # This ensures consistent numeric types
        raw_data = raw_data.apply(pd.to_numeric, errors="coerce")

        # Replace the missing value marker as float (in case it was read as float)
        missing_value = 1.00000000000000e99
        raw_data.replace(missing_value, np.nan, inplace=True)

        # Impute missing values
        imputer = SimpleImputer(strategy="mean")
        cleaned_data = pd.DataFrame(imputer.fit_transform(raw_data))

        return cleaned_data
    except Exception as e:
        print(f"Error loading {file_path}: {e}", file=sys.stderr)
        raise


def load_lables(file_path):
    try:
        labels = pd.read_csv(file_path, header=None)
        labels = labels.values.ravel()
        labels = labels.astype(int)
        return labels
    except Exception as e:
        print(f"Error loading labels from {file_path}: {e}", file=sys.stderr)
        raise


def evaluate_classifiers(
    X_train, y_train, dataset_name, use_balanced_weights=False, use_smote=False
):
    """
    Evaluate multiple classifiers using cross-validation
    Returns a dictionary with accuracy and precision scores for each classifier

    Args:
        use_balanced_weights: If True, use class_weight='balanced' for imbalanced datasets
        use_smote: If True, use SMOTE for oversampling minority classes
    """
    results = {}

    # Standardize features for SVM and Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Create SMOTE object if needed
    # Use k_neighbors=1 to handle very small minority classes in CV folds
    # This prevents errors when a class has fewer samples than k_neighbors
    smote = SMOTE(random_state=42, k_neighbors=1) if use_smote else None

    # Define classifiers with optional balanced class weights for imbalanced datasets
    # For imbalanced datasets, use optimized hyperparameters
    if use_balanced_weights:
        classifiers = {
            "Logistic Regression": LogisticRegression(
                max_iter=2000,  # More iterations for convergence
                random_state=42,
                class_weight="balanced",
                C=1.0,  # Regularization strength
            ),
            "SVM": SVC(
                random_state=42,
                class_weight="balanced",
                kernel="rbf",  # RBF kernel often works better
                C=10.0,  # Higher C for imbalanced data
                gamma="scale",
            ),
            # Use weighted KNN for imbalanced datasets (distance-based weighting)
            "KNN": KNeighborsClassifier(
                n_neighbors=7,  # Slightly more neighbors for stability
                weights="distance",  # Weight by distance (helps with imbalanced data)
                metric="euclidean",
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=300,  # More trees for better performance
                random_state=42,
                class_weight="balanced",
                max_depth=20,  # Limit depth to prevent overfitting
                min_samples_split=5,  # Require more samples to split (helps with minority classes)
                min_samples_leaf=2,  # Minimum samples in leaf
                max_features="sqrt",  # Use sqrt of features for each tree
            ),
            # Neural Network - Multi-layer Perceptron
            "Neural Network": MLPClassifier(
                hidden_layer_sizes=(100, 50),  # Two hidden layers
                max_iter=1000,
                random_state=42,
                early_stopping=True,  # Stop if no improvement
                validation_fraction=0.1,
            ),
            # Naive Bayes - fast and works well with many features
            "Naive Bayes": GaussianNB(),
            # Decision Tree - simple but interpretable
            "Decision Tree": DecisionTreeClassifier(
                random_state=42,
                class_weight="balanced",
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
            ),
        }
    else:
        classifiers = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "SVM": SVC(random_state=42, kernel="rbf", C=1.0),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Neural Network": MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42,
                early_stopping=True,
            ),
            "Naive Bayes": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=10),
        }

    # For precision, we need to use 'macro' average for multi-class
    # Use a custom function to handle non-contiguous labels properly
    def precision_macro_scorer(y_true, y_pred):
        """Custom precision scorer that handles non-contiguous labels"""
        try:
            return precision_score(
                y_true, y_pred, average="macro", zero_division=0, labels=None
            )
        except Exception:
            # Fallback: calculate manually if there's an issue
            unique_labels = np.unique(np.concatenate([y_true, y_pred]))
            return precision_score(
                y_true, y_pred, average="macro", zero_division=0, labels=unique_labels
            )

    precision_scorer = make_scorer(precision_macro_scorer)

    # Use StratifiedKFold for better handling of imbalanced datasets
    # This ensures each fold maintains the class distribution
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in classifiers.items():
        # Determine which models need scaling
        # Models that typically benefit from scaling:
        # - SVM, Logistic Regression, Neural Network, KNN, Naive Bayes
        # - For imbalanced datasets, scale all models
        needs_scaling = use_balanced_weights or name in [
            "SVM",
            "Logistic Regression",
            "Neural Network",
            "KNN",
            "Naive Bayes",
        ]

        if needs_scaling:
            X_used = X_train_scaled
        else:
            X_used = X_train

        # Create pipeline with SMOTE if needed
        # SMOTE must be applied within CV to avoid data leakage
        # Use try-except to handle cases where SMOTE fails in some CV folds
        if use_smote and smote is not None:
            try:
                # Create pipeline: SMOTE -> Classifier
                pipeline = ImbPipeline([("smote", smote), ("classifier", clf)])
                model = pipeline
            except Exception:
                # If pipeline creation fails, fall back to classifier without SMOTE
                model = clf
        else:
            model = clf

        # Cross-validation with error handling
        # If SMOTE fails in any fold, it will raise ValueError
        try:
            cv_accuracy = cross_val_score(
                model, X_used, y_train, cv=cv, scoring="accuracy"
            )
            cv_precision = cross_val_score(
                model, X_used, y_train, cv=cv, scoring=precision_scorer
            )
        except ValueError:
            # If SMOTE fails in CV (e.g., too few samples in a fold), try without SMOTE
            cv_accuracy = cross_val_score(
                clf, X_used, y_train, cv=cv, scoring="accuracy"
            )
            cv_precision = cross_val_score(
                clf, X_used, y_train, cv=cv, scoring=precision_scorer
            )

        results[name] = {
            "accuracy_mean": cv_accuracy.mean(),
            "accuracy_std": cv_accuracy.std(),
            "precision_mean": cv_precision.mean(),
            "precision_std": cv_precision.std(),
        }

        print(f"{dataset_name} - {name}:")
        print(f"  Accuracy: {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std() * 2:.4f})")
        print(
            f"  Precision: {cv_precision.mean():.4f} (+/- {cv_precision.std() * 2:.4f})"
        )
        print()

    return results


def train_and_predict(
    X_train,
    y_train,
    X_test,
    classifier_name,
    use_scaling=False,
    use_balanced_weights=False,
    use_smote=False,
):
    """
    Train a classifier and make predictions on test data

    Args:
        use_balanced_weights: If True, use class_weight='balanced' for imbalanced datasets
        use_smote: If True, use SMOTE for oversampling minority classes
    """
    # Determine which models need scaling
    # Models that typically benefit from scaling:
    # - SVM, Logistic Regression, Neural Network, KNN, Naive Bayes
    # - For imbalanced datasets, scale all models
    needs_scaling = (
        use_balanced_weights
        or use_scaling
        or classifier_name
        in [
            "SVM",
            "Logistic Regression",
            "Neural Network",
            "KNN",
            "Naive Bayes",
        ]
    )

    if needs_scaling:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_train_used = X_train_scaled
        X_test_used = X_test_scaled
    else:
        X_train_used = X_train
        X_test_used = X_test

    if classifier_name == "Logistic Regression":
        clf = LogisticRegression(
            max_iter=2000 if use_balanced_weights else 1000,
            random_state=42,
            class_weight="balanced" if use_balanced_weights else None,
            C=1.0,
        )
    elif classifier_name == "SVM":
        clf = SVC(
            random_state=42,
            class_weight="balanced" if use_balanced_weights else None,
            kernel="rbf",
            C=10.0 if use_balanced_weights else 1.0,
            gamma="scale",
        )
    elif classifier_name == "KNN":
        if use_balanced_weights:
            # Use weighted KNN for imbalanced datasets
            clf = KNeighborsClassifier(
                n_neighbors=7, weights="distance", metric="euclidean"
            )
        else:
            clf = KNeighborsClassifier(n_neighbors=5)
    elif classifier_name == "Random Forest":
        if use_balanced_weights:
            clf = RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features="sqrt",
            )
        else:
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
    elif classifier_name == "Neural Network":
        clf = MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=1000 if use_balanced_weights else 500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
        )
    elif classifier_name == "Naive Bayes":
        clf = GaussianNB()
    elif classifier_name == "Decision Tree":
        if use_balanced_weights:
            clf = DecisionTreeClassifier(
                random_state=42,
                class_weight="balanced",
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
            )
        else:
            clf = DecisionTreeClassifier(random_state=42, max_depth=10)
    else:
        raise ValueError(f"Unknown classifier: {classifier_name}")

    # Apply SMOTE if needed (only on training data, not test data)
    # Use k_neighbors=1 to handle very small minority classes
    if use_smote:
        try:
            smote = SMOTE(random_state=42, k_neighbors=1)
            X_train_used, y_train = smote.fit_resample(X_train_used, y_train)
            print(f"  Applied SMOTE: Training samples increased to {len(X_train_used)}")
        except ValueError as e:
            # If SMOTE fails (e.g., too few samples), fall back to no SMOTE
            print(f"  ⚠️  SMOTE failed ({str(e)[:50]}...), continuing without SMOTE")

    clf.fit(X_train_used, y_train)
    predictions = clf.predict(X_test_used)
    return predictions


def find_best_classifier(results):
    """
    Find the best classifier based on a combination of accuracy and precision
    """
    best_score = -1
    best_classifier = None

    for name, scores in results.items():
        # Handle NaN precision values
        accuracy = scores["accuracy_mean"]
        precision = scores["precision_mean"]

        # If precision is NaN, use only accuracy
        if np.isnan(precision):
            combined_score = accuracy
        else:
            # Combined score: average of accuracy and precision
            combined_score = (accuracy + precision) / 2

        if combined_score > best_score:
            best_score = combined_score
            best_classifier = name

    return best_classifier


# Load all datasets
print("Loading datasets...", end=" ", flush=True)
label1 = load_lables("classification/TrainLabel1.txt")
label2 = load_lables("classification/TrainLabel2.txt")
label3 = load_lables("classification/TrainLabel3.txt")
label4 = load_lables("classification/TrainLabel4.txt")

train_data1 = load_and_clean("classification/TrainData1.txt")
train_data2 = load_and_clean("classification/TrainData2.txt")
train_data3 = load_and_clean("classification/TrainData3.txt")
train_data4 = load_and_clean("classification/TrainData4.txt")

test_data1 = load_and_clean("classification/TestData1.txt")
test_data2 = load_and_clean("classification/TestData2.txt")
test_data3 = load_and_clean("classification/TestData3.txt")
test_data4 = load_and_clean("classification/TestData4.txt")

# Convert to numpy arrays for sklearn (suppress any output)
train_data1 = train_data1.values
train_data2 = train_data2.values
train_data3 = train_data3.values
train_data4 = train_data4.values

test_data1 = test_data1.values
test_data2 = test_data2.values
test_data3 = test_data3.values
test_data4 = test_data4.values
print("Done!")

# Store datasets in a list for easier processing
datasets = [
    (train_data1, label1, test_data1, "Dataset 1"),
    (train_data2, label2, test_data2, "Dataset 2"),
    (train_data3, label3, test_data3, "Dataset 3"),
    (train_data4, label4, test_data4, "Dataset 4"),
]

print("=" * 80)
print("EVALUATING CLASSIFIERS ON ALL DATASETS")
print("=" * 80)
print()

# Evaluate all classifiers on each dataset
all_results = []
best_classifiers = []

# Datasets that are highly imbalanced and need balanced class weights
# Based on class distribution analysis:
# - Dataset 1: Imbalance ratio 36.00 (highly imbalanced)
# - Dataset 4: Imbalance ratio 67.29 (extremely imbalanced)
imbalanced_datasets = ["Dataset 1", "Dataset 4"]

for i, (X_train, y_train, X_test, dataset_name) in enumerate(datasets, 1):
    print(f"\n{'=' * 80}")
    print(f"EVALUATING {dataset_name}")
    print(f"{'=' * 80}")
    print()

    # Use balanced class weights and SMOTE for imbalanced datasets
    use_balanced = dataset_name in imbalanced_datasets
    use_smote = use_balanced  # Use SMOTE for imbalanced datasets
    if use_balanced:
        print(
            f"⚠️  Using class_weight='balanced' and SMOTE for {dataset_name} (highly imbalanced)"
        )
        print()

    # Evaluate all classifiers
    results = evaluate_classifiers(
        X_train,
        y_train,
        dataset_name,
        use_balanced_weights=use_balanced,
        use_smote=use_smote,
    )
    all_results.append((dataset_name, results))

    # Find best classifier
    best_classifier = find_best_classifier(results)
    best_classifiers.append(best_classifier)

    print(f"Best classifier for {dataset_name}: {best_classifier}")
    print()

# Print summary
print("\n" + "=" * 80)
print("SUMMARY OF RESULTS")
print("=" * 80)
print()

for (dataset_name, results), best_clf in zip(all_results, best_classifiers):
    print(f"\n{dataset_name}:")
    print("-" * 60)
    for name, scores in results.items():
        marker = " <-- BEST" if name == best_clf else ""
        precision_str = (
            f"{scores['precision_mean']:.4f}"
            if not np.isnan(scores["precision_mean"])
            else "nan"
        )
        print(
            f"  {name:20s} | Accuracy: {scores['accuracy_mean']:.4f} | Precision: {precision_str}{marker}"
        )

# Generate predictions using best classifier for each dataset
print("\n" + "=" * 80)
print("GENERATING PREDICTIONS")
print("=" * 80)
print()

# Create classification_results directory if it doesn't exist
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)
print(f"Results will be saved to: {results_dir}/")
print()

for i, ((X_train, y_train, X_test, dataset_name), best_clf) in enumerate(
    zip(datasets, best_classifiers), 1
):
    print(f"Training {best_clf} on {dataset_name} and generating predictions...")

    # Determine if scaling is needed
    # For imbalanced datasets, always use scaling for all models
    # For balanced datasets, only scale SVM and Logistic Regression
    use_balanced = dataset_name in imbalanced_datasets
    use_smote = use_balanced  # Use SMOTE for imbalanced datasets
    use_scaling = use_balanced or (best_clf in ["SVM", "Logistic Regression"])

    # Train and predict
    predictions = train_and_predict(
        X_train,
        y_train,
        X_test,
        best_clf,
        use_scaling,
        use_balanced_weights=use_balanced,
        use_smote=use_smote,
    )

    # Save predictions to file with new naming format
    output_file = f"{results_dir}/Antony_Fawwaz_Classification{i}.txt"
    np.savetxt(output_file, predictions, fmt="%d")
    print(f"Predictions saved to {output_file}")
    print(f"Number of predictions: {len(predictions)}")
    print()

print("=" * 80)
print("ALL PREDICTIONS GENERATED SUCCESSFULLY!")
print("=" * 80)
