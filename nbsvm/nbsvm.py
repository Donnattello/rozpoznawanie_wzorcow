
import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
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

    # Unigrams and unigrams + bigrams
    configurations = {
        "uni": (1, 1),
        "bi": (1, 2)
    }

    for feature_name, ngram_range in configurations.items():

        print("\n" + "=" * 50)
        print("FEATURES:", feature_name.upper())
        print("=" * 50)

        # Each fold gets its own vectorizer
        for fold, (train_idx, test_idx) in enumerate(
            skf.split(texts, labels), start=1
        ):

            print(f"\nFOLD {fold}/10")

            X_train_text = texts[train_idx]
            X_test_text = texts[test_idx]

            y_train = labels[train_idx]
            y_test = labels[test_idx]

            # Create vocabulary using ONLY training data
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

            print("Training documents:", X_train.shape[0])
            print("Testing documents:", X_test.shape[0])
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
    results.to_csv("fold_results_RT-s.csv", index=False)

    # Mean and standard deviation
    summary = results.groupby("Method").agg(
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

    summary.to_csv("results_RT-s.csv")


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


# import os
# import subprocess
# import numpy as np
# import argparse
# from collections import Counter

# def tokenize(sentence, grams):
#     words = sentence.split()
#     tokens = []
#     for gram in grams:
#         for i in range(len(words) - gram + 1):
#             tokens += ["_*_".join(words[i:i+gram])]
#     return tokens

# def build_dict(f, grams):
#     dic = Counter()
#     with open(f, encoding="utf-8") as source:
#         for sentence in source:
#             dic.update(tokenize(sentence, grams))
#     return dic

# def process_files(file_pos, file_neg, dic, r, outfn, grams):
#     output = []
#     for label, filename in zip(["1", "-1"], [file_pos, file_neg]):
#         with open(filename, encoding="utf-8") as source:
#             for sentence in source:
#                 indexes = sorted({dic[token] for token in tokenize(sentence, grams) if token in dic})
#                 line = [label]
#                 line.extend("%i:%f" % (i + 1, r[i]) for i in indexes)
#                 output.append(" ".join(line))
#     with open(outfn, "w", encoding="utf-8", newline="\n") as destination:
#         destination.write("\n".join(output))

# def compute_ratio(poscounts, negcounts, alpha=1):
#     alltokens = list(set(poscounts) | set(negcounts))
#     dic = dict((t, i) for i, t in enumerate(alltokens))
#     d = len(dic)
#     print("computing r...")
#     p, q = np.ones(d) * alpha , np.ones(d) * alpha
#     for t in alltokens:
#         p[dic[t]] += poscounts[t]
#         q[dic[t]] += negcounts[t]
#     p /= abs(p).sum()
#     q /= abs(q).sum()
#     r = np.log(p/q)
#     return dic, r
 
# def main(ptrain, ntrain, ptest, ntest, out, liblinear, ngram):
#     ngram = [int(i) for i in ngram]
#     print("counting...")
#     poscounts = build_dict(ptrain, ngram)         
#     negcounts = build_dict(ntrain, ngram)         
    
#     dic, r = compute_ratio(poscounts, negcounts)
#     print("processing files...")
#     process_files(ptrain, ntrain, dic, r, "train-nbsvm.txt", ngram)
#     process_files(ptest, ntest, dic, r, "test-nbsvm.txt", ngram)
    
#     trainsvm = os.path.join(liblinear, "train")
#     predictsvm = os.path.join(liblinear, "predict")
#     if os.name == "nt":
#         if not os.path.isfile(trainsvm):
#             trainsvm += ".exe"
#         if not os.path.isfile(predictsvm):
#             predictsvm += ".exe"
#     subprocess.run([trainsvm, "-s", "0", "train-nbsvm.txt", "model.logreg"], check=True)
#     subprocess.run([predictsvm, "-b", "1", "test-nbsvm.txt", "model.logreg", out], check=True)
#     for filename in ("model.logreg", "train-nbsvm.txt", "test-nbsvm.txt"):
#         os.remove(filename)
        
# if __name__ == "__main__":
#     """
#     Usage :

#     python nbsvm.py --liblinear /PATH/liblinear-1.96\
#         --ptrain /PATH/data/full-train-pos.txt\
#         --ntrain /PATH/data/full-train-neg.txt\
#         --ptest /PATH/data/test-pos.txt\
#         --ntest /PATH/data/test-neg.txt\
#          --ngram 123 --out TEST-SCORE
#     """

#     parser = argparse.ArgumentParser(description='Run NB-SVM on some text files.')
#     parser.add_argument('--liblinear', help='path of liblinear install e.g. */liblinear-1.96')
#     parser.add_argument('--ptrain', help='path of the text file TRAIN POSITIVE')
#     parser.add_argument('--ntrain', help='path of the text file TRAIN NEGATIVE')
#     parser.add_argument('--ptest', help='path of the text file TEST POSITIVE')
#     parser.add_argument('--ntest', help='path of the text file TEST NEGATIVE')
#     parser.add_argument('--out', help='path and fileename for score output')
#     parser.add_argument('--ngram', help='N-grams considered e.g. 123 is uni+bi+tri-grams')
#     args = vars(parser.parse_args())

#     main(**args)
