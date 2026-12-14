
import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. LOAD DATA
# ==========================================

def load_data(pos_file, neg_file):

    with open(pos_file, encoding="utf-8") as f:
        positive = [line.strip() for line in f if line.strip()]

    with open(neg_file, encoding="utf-8") as f:
        negative = [line.strip() for line in f if line.strip()]

    texts = positive + negative

    labels = (
        [1] * len(positive) +
        [0] * len(negative)
    )

    print("Positive documents:", len(positive))
    print("Negative documents:", len(negative))
    print("Total documents:", len(texts))

    return np.array(texts), np.array(labels)


# ==========================================
# 2. NB LOG-COUNT RATIO
# ==========================================

def compute_ratio(X, y, alpha=1.0):

    positive = np.asarray(X[y == 1].sum(axis=0)).flatten()
    negative = np.asarray(X[y == 0].sum(axis=0)).flatten()

    p = positive + alpha
    q = negative + alpha

    p = p / p.sum()
    q = q / q.sum()

    r = np.log(p / q)

    return r


# ==========================================
# 3. EVALUATION
# ==========================================

def evaluate(model, X_train, X_test, y_train, y_test):

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0)
    }


# ==========================================
# 4. CROSS VALIDATION
# ==========================================

def run_experiments(texts, labels):

    skf = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    results = []

    # Training data percentages
    training_percentages = [10, 30, 100]

    # Unigrams and unigrams + bigrams
    configurations = {
        "uni": (1, 1),
        "bi": (1, 2)
    }

    for feature_name, ngram_range in configurations.items():

        print("\n" + "=" * 50)
        print("FEATURES:", feature_name.upper())
        print("=" * 50)

        for fold, (train_idx, test_idx) in enumerate(
            skf.split(texts, labels), start=1
        ):

            print(f"\nFOLD {fold}/10")

            # Full fold training and testing data
            X_train_full = texts[train_idx]
            X_test_text = texts[test_idx]

            y_train_full = labels[train_idx]
            y_test = labels[test_idx]

            # Test set remains unchanged (100%)
            print("Testing documents:", len(X_test_text))

            # Experiment with different training sizes
            for percentage in training_percentages:

                print(f"\n--- Training data: {percentage}% ---")

                # ----------------------------------
                # STRATIFIED TRAINING SUBSAMPLING
                # ----------------------------------

                if percentage == 100:

                    X_train_text = X_train_full
                    y_train = y_train_full

                else:

                    X_train_text, _, y_train, _ = train_test_split(
                        X_train_full,
                        y_train_full,
                        train_size=percentage / 100,
                        stratify=y_train_full,
                        random_state=42
                    )

                print("Training documents:", len(X_train_text))
                print("Positive:", np.sum(y_train == 1))
                print("Negative:", np.sum(y_train == 0))

                # ----------------------------------
                # VECTORIZATION
                # Vocabulary ONLY from selected training data
                # ----------------------------------

                vectorizer = CountVectorizer(
                    tokenizer=str.split,
                    preprocessor=None,
                    token_pattern=None,
                    lowercase=False,
                    binary=True,
                    ngram_range=ngram_range
                )

                X_train = vectorizer.fit_transform(X_train_text)
                X_test = vectorizer.transform(X_test_text)

                print("Features:", X_train.shape[1])

                # ----------------------------------
                # MNB
                # ----------------------------------

                mnb = MultinomialNB(alpha=1.0)

                scores = evaluate(
                    mnb,
                    X_train,
                    X_test,
                    y_train,
                    y_test
                )

                results.append({
                    "Training_Percentage": percentage,
                    "Method": f"MNB-{feature_name}",
                    "Fold": fold,
                    **scores
                })

                # ----------------------------------
                # SVM
                # ----------------------------------

                svm = LinearSVC(
                    C=1.0,
                    loss="squared_hinge",
                    penalty="l2",
                    dual="auto",
                    max_iter=10000,
                    random_state=42
                )

                scores = evaluate(
                    svm,
                    X_train,
                    X_test,
                    y_train,
                    y_test
                )

                results.append({
                    "Training_Percentage": percentage,
                    "Method": f"SVM-{feature_name}",
                    "Fold": fold,
                    **scores
                })

                # ----------------------------------
                # NBSVM
                # ----------------------------------

                r = compute_ratio(
                    X_train,
                    y_train,
                    alpha=1.0
                )

                X_train_nb = X_train.multiply(r)
                X_test_nb = X_test.multiply(r)

                nbsvm = LinearSVC(
                    C=1.0,
                    loss="squared_hinge",
                    penalty="l2",
                    dual="auto",
                    max_iter=10000,
                    random_state=42
                )

                scores = evaluate(
                    nbsvm,
                    X_train_nb,
                    X_test_nb,
                    y_train,
                    y_test
                )

                results.append({
                    "Training_Percentage": percentage,
                    "Method": f"NBSVM-{feature_name}",
                    "Fold": fold,
                    **scores
                })

    return pd.DataFrame(results)


# ==========================================
# 5. RESULTS
# ==========================================

def save_results(results):

    # Results for every fold
    results.to_csv(
        "fold_results_training_sizes_long.csv",
        index=False
    )

    # Mean and standard deviation
    summary = results.groupby(
        ["Training_Percentage", "Method"]
    ).agg(
        Accuracy_mean=("Accuracy", "mean"),
        Accuracy_std=("Accuracy", "std"),

        Precision_mean=("Precision", "mean"),
        Precision_std=("Precision", "std"),

        Recall_mean=("Recall", "mean"),
        Recall_std=("Recall", "std"),

        F1_mean=("F1", "mean"),
        F1_std=("F1", "std")
    )

    print("\n========== FINAL RESULTS ==========")
    print(summary.round(4))

    summary.to_csv("results_training_sizes_long.csv")


# ==========================================
# 6. MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--pos", required=True)
    parser.add_argument("--neg", required=True)

    args = parser.parse_args()

    texts, labels = load_data(
        args.pos,
        args.neg
    )

    results = run_experiments(
        texts,
        labels
    )

    save_results(results)

    print("\nExperiments completed!")
