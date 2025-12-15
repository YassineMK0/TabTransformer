# TabTransformer for Tabular Data Classification
Traditional deep learning models struggle here, while tree-based models (XGBoost) dominate.
This is conceptually similar to NLP, where words attend to other words—but here:

Tokens = features

Sentence = row/sample
## Project Overview

   This project implements a **Transformer-based architecture (TabTransformer)** for **classification on tabular datasets**. The goal is to demonstrate how self-attention mechanisms can model complex feature interactions in structured data, and to compare their performance against strong classical baselines such as **Scikit-learn models** and **XGBoost**.

The project is designed as a **research-oriented and reproducible pipeline**, suitable for academic projects, PFE, or benchmarking studies using **UCI datasets (32,000+ samples)**.

---

## Objectives

* Implement the **TabTransformer architecture** using PyTorch
* Apply the model to **real-world tabular datasets**
* Conduct **ablation studies** on attention depth, number of heads, and embedding strategies
* Compare performance with **classical ML models** (Logistic Regression, Random Forest, XGBoost)
* Build **automated preprocessing pipelines** for feature engineering and normalization

---

## Technologies Used

* **Python 3**
* **PyTorch** – deep learning framework
* **Scikit-learn** – preprocessing, baselines, evaluation
* **XGBoost** – gradient boosting benchmark
* **Pandas / NumPy** – data manipulation

---

## Dataset

The experiments are conducted on **tabular datasets from the UCI Machine Learning Repository**, containing:

* Numerical features (continuous values)
* Categorical features (low to high cardinality)
* Binary or multi-class target variables

The datasets are large enough (32k+ samples) to justify the use of deep learning models.

---

## Data Preprocessing Pipeline

The preprocessing stage is fully automated and consists of:

### 1. Feature Type Separation

* **Categorical features**: detected via data types (object / category)
* **Numerical features**: continuous integer or float values

### 2. Categorical Encoding

* Each categorical feature is mapped to integer indices
* An **embedding layer** is learned for each categorical column

### 3. Numerical Feature Processing

* Missing values are handled (mean or median imputation)
* Features are normalized using **standardization (z-score)**

### 4. Train / Validation Split

* Stratified splitting to preserve class balance

---

## Model Architecture: TabTransformer

### Key Idea

Instead of applying attention over time (as in NLP), **TabTransformer applies self-attention over feature embeddings**, allowing the model to learn contextual relationships between columns.

### Architecture Components

1. **Embedding Layer**

   * Each categorical feature is embedded into a dense vector space

2. **Transformer Encoder**

   * Multi-head self-attention layers
   * Learns interactions between categorical features

3. **Feature Concatenation**

   * Output embeddings are flattened
   * Numerical features are concatenated

4. **MLP Head**

   * Fully connected layers
   * Outputs class logits

---

## Training Procedure

* Loss Function: Binary Cross-Entropy or Cross-Entropy
* Optimizer: Adam
* Batch Training using DataLoader
* Early stopping based on validation loss

---

## Ablation Studies

To understand the impact of architectural choices, several ablation experiments are conducted:

| Parameter           | Values Tested     |
| ------------------- | ----------------- |
| Transformer depth   | 1, 2, 4, 6 layers |
| Attention heads     | 2, 4, 8           |
| Embedding dimension | 16, 32, 64        |
| Normalization       | With / Without    |

Each configuration is evaluated using identical training conditions.

---

## Baseline Models

The TabTransformer is compared against strong classical baselines:

* **Logistic Regression**
* **Random Forest Classifier**
* **XGBoost Classifier**

All baseline models use identical preprocessing for fairness.

---

## Evaluation Metrics

* Accuracy
* Precision / Recall / F1-score
* ROC-AUC (for binary classification)
* Training time and model complexity

---

## Results & Observations

* TabTransformer captures **non-linear feature interactions** effectively
* Performs competitively with XGBoost on mixed categorical-numerical data
* Attention depth improves performance up to a point, after which overfitting may occur
* Embedding-based representations outperform one-hot encoding for high-cardinality features

---

## Project Structure

```
├── data/
│   └── dataset.csv
├── preprocessing/
│   └── pipeline.py
├── models/
│   └── tabtransformer.py
├── train.py
├── evaluate.py
├── experiments/
│   └── ablation_study.py
└── README.md
```

---

## How to Run

1. Install dependencies
2. Place dataset in the `data/` directory
3. Run preprocessing and training scripts
4. Evaluate results and compare with baselines

---

## Conclusion

This project demonstrates that **Transformer-based architectures are effective for tabular data**, especially when categorical features dominate. Through careful preprocessing and architectural tuning, TabTransformer can rival or exceed traditional machine learning methods while offering better feature interaction modeling.

---

## Future Improvements

* Hyperparameter optimization (Optuna)
* Multi-class classification support
* Explainability using attention visualization
* GPU acceleration and mixed precision training
