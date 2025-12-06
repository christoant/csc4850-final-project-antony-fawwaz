# Machine Learning Project - Classification and Spam Detection

This project implements machine learning solutions for two main tasks:
1. **Multi-class Classification** - Classification across 4 different datasets
2. **Spam Email Detection** - Binary classification for spam/ham detection

## Project Overview

### Classification Task
Evaluates and compares 7 different machine learning models across 4 datasets with varying characteristics:
- **Dataset 1**: 5 classes, 150 samples, 3312 features (highly imbalanced)
- **Dataset 2**: 11 classes, 100 samples, 9182 features (relatively balanced)
- **Dataset 3**: 9 classes, 2547 samples, 112 features (very balanced)
- **Dataset 4**: 6 classes, 1119 samples, 11 features (extremely imbalanced)

### Spam Detection Task
Compares multiple models to identify the best performing classifier for spam email detection using TF-IDF vectorization and text preprocessing.

## Features

- **7 ML Models**: Logistic Regression, SVM, KNN, Random Forest, Neural Network, Naive Bayes, Decision Tree
- **Handles Imbalanced Data**: Uses `class_weight='balanced'` and SMOTE for imbalanced datasets
- **Comprehensive Evaluation**: 5-fold cross-validation with accuracy and precision metrics
- **Automatic Model Selection**: Selects best model based on combined accuracy and precision scores
- **Class Distribution Analysis**: Visualizes and analyzes class distributions for each dataset

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

### Dependencies
- numpy >= 1.20.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.3.0
- seaborn >= 0.11.0
- imbalanced-learn >= 0.10.0

## Project Structure

```
.
├── classification.py              # Main classification script
├── spam_compare.py                # Spam detection script
├── analyze_class_distribution.py  # Class distribution analysis
├── requirements.txt               # Python dependencies
├── classification/                # Classification datasets
│   ├── TrainData1-4.txt
│   ├── TrainLabel1-4.txt
│   └── TestData1-4.txt
├── Spam Email Detection/          # Spam detection datasets
│   ├── spam_train1.csv
│   ├── spam_train2.csv
│   └── spam_test.csv
└── results/                       # Output predictions
    ├── Antony_Fawwaz_Classification1.txt
    ├── Antony_Fawwaz_Classification2.txt
    ├── Antony_Fawwaz_Classification3.txt
    ├── Antony_Fawwaz_Classification4.txt
    └── Antony_Fawwaz_Spam.txt
```

## Usage

### 1. Classification Task

Run the classification script to evaluate all models and generate predictions:

```bash
python3 classification.py
```

**What it does:**
- Loads and preprocesses all 4 datasets
- Handles missing values (represented as `1.00000000000000e+99`)
- Evaluates 7 models using 5-fold cross-validation
- Automatically applies SMOTE and balanced class weights for imbalanced datasets (Dataset 1 & 4)
- Selects the best model for each dataset
- Generates predictions and saves to `results/` folder

**Output Files:**
- `results/Antony_Fawwaz_Classification1.txt`
- `results/Antony_Fawwaz_Classification2.txt`
- `results/Antony_Fawwaz_Classification3.txt`
- `results/Antony_Fawwaz_Classification4.txt`

Each file contains one prediction per line (integer class labels).

### 2. Class Distribution Analysis

Analyze class distributions and generate visualizations:

```bash
python3 analyze_class_distribution.py
```

**Output:**
- `classification/class_distribution_analysis.png` - Visualization of class distributions
- Detailed statistics and recommendations for each dataset

### 3. Spam Detection

Run the spam detection script:

```bash
python3 spam_compare.py
```

Or with custom paths:

```bash
python3 spam_compare.py \
  --train1 "Spam Email Detection/spam_train1.csv" \
  --train2 "Spam Email Detection/spam_train2.csv" \
  --test "Spam Email Detection/spam_test.csv" \
  --out "Antony_Fawwaz_Spam.txt"
```

**What it does:**
- Loads and combines training datasets
- Compares 6 models: Logistic Regression, Linear SVM, Complement Naive Bayes, Decision Tree, Random Forest, MLPClassifier
- Uses GridSearchCV for hyperparameter tuning
- Selects best model based on F1 score and ROC-AUC
- Generates predictions

**Output:**
- `results/Antony_Fawwaz_Spam.txt` - Predictions (0 for ham, 1 for spam)

## Model Details

### Classification Models

All models are evaluated with the following configurations:

**For Imbalanced Datasets (Dataset 1 & 4):**
- Uses `class_weight='balanced'` for Logistic Regression, SVM, Random Forest, Decision Tree
- Applies SMOTE (Synthetic Minority Oversampling Technique) for oversampling
- Uses weighted KNN (`weights='distance'`)
- Optimized hyperparameters (e.g., Random Forest with 300 trees, max_depth=20)

**For Balanced Datasets (Dataset 2 & 3):**
- Standard configurations
- No SMOTE or balanced weights needed

### Spam Detection Models

- **TF-IDF Vectorization**: 1-2 grams, min_df=2, max_df=0.95
- **Text Preprocessing**: Lowercase, URL/email replacement, number normalization
- **Model Selection**: Based on F1 score with ROC-AUC as tie-breaker

## Techniques Used

1. **Handling Missing Values**: Mean imputation for missing values
2. **Feature Scaling**: StandardScaler for models that require it (SVM, Logistic Regression, Neural Network, KNN, Naive Bayes)
3. **Cross-Validation**: StratifiedKFold (5 folds) to maintain class distribution
4. **Imbalanced Data Handling**:
   - `class_weight='balanced'` - Automatically adjusts class weights
   - SMOTE - Creates synthetic samples for minority classes
5. **Hyperparameter Optimization**: GridSearchCV for spam detection models

## Results Format

All prediction files are text files with one prediction per line:
- **Classification**: Integer class labels (e.g., 1, 2, 3, 4, 5)
- **Spam Detection**: Binary labels (0 = ham, 1 = spam)

## Notes

- The classification script automatically detects imbalanced datasets and applies appropriate techniques
- SMOTE may fail for very small classes in some CV folds; the code handles this gracefully
- All random states are set to 42 for reproducibility
- Results are saved in the `results/` folder automatically

## Author

Antony Fawwaz

## License

This project is for academic purposes (CSC 4850 - Machine Learning).

