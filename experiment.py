"""Hold out complete synthetic ticket scenarios, not individual near-duplicates."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

SEED = 408
CASES = {
    "access": [
        ("signin", "cannot sign into my account"),
        ("second-factor", "login verification code not arriving"),
        ("password", "password reset email never arrived"),
        ("permission", "why do I get access denied on login"),
        ("locked", "my account is locked after failed attempts"),
        ("invite", "new account invitation has expired"),
        ("devices", "cannot sign in from a new device"),
    ],
    "delivery": [
        ("parcel-status", "where is my order parcel"),
        ("late", "shipping delivery date has passed"),
        ("address", "need to update delivery address for my order"),
        ("tracking", "parcel tracking has not updated"),
        ("courier", "courier marked my delivery complete but I received nothing"),
        ("pickup", "parcel is missing at the pickup point"),
        ("split-order", "only part of my shipment was delivered"),
    ],
    "billing": [
        ("invoice", "need a copy of my payment invoice"),
        ("duplicate", "my card payment was charged twice"),
        ("price", "invoice has unexpected service charge"),
        ("refund", "refund has not appeared on my card"),
        ("subscription", "subscription payment was taken after cancellation"),
        ("method", "cannot update payment card for billing"),
        ("tax", "correct my tax details on the invoice"),
    ],
}
PREFIX = ("hi", "please help", "urgent", "hello support", "quick question", "thanks")
SUFFIX = ("today", "since yesterday", "for my account", "for this order", "can you check", "")
COUNTS = {"access": 14, "delivery": 21, "billing": 28}


def make_data(seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for label, cases in CASES.items():
        for scenario, core in cases:
            variants = [(a, b) for a in PREFIX for b in SUFFIX]
            for i in rng.permutation(len(variants))[:COUNTS[label]]:
                a, b = variants[i]
                rows.append((scenario, " ".join(x for x in (a, core, b) if x), label))
    return pd.DataFrame(rows, columns=["scenario", "text", "label"])


def split(data, seed=SEED):
    """Use exactly two unseen scenario families per label in the holdout."""
    rng = np.random.default_rng(seed)
    held_out = []
    for _, subset in data.groupby("label", sort=True):
        groups = sorted(subset["scenario"].unique())
        held_out.extend(rng.choice(groups, 2, replace=False))
    mask = data["scenario"].isin(held_out)
    return data.loc[~mask].copy(), data.loc[mask].copy()


def word_model():
    """Reference model used by both the CLI and the notebook."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        LogisticRegression(C=1.0, max_iter=500),
    )


def evaluate(train, test):
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg": word_model(),
    }
    out = test.copy()
    rows = []
    for name, model in models.items():
        model.fit(train["text"], train["label"])
        pred = model.predict(test["text"])
        out[name] = pred
        rows.append((name, accuracy_score(test["label"], pred),
                     f1_score(test["label"], pred, average="macro", zero_division=0)))
    metrics = pd.DataFrame(rows, columns=["model", "accuracy", "macro_f1"]).set_index("model")
    return metrics, out


def draw(predictions):
    import matplotlib.pyplot as plt
    labels = sorted(CASES)
    matrix = confusion_matrix(predictions["label"], predictions["tfidf_logreg"], labels=labels)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
           yticklabels=labels, xlabel="Predicted label", ylabel="True label",
           title="Unseen scenario confusion matrix")
    for row, col in np.ndindex(matrix.shape):
        ax.text(col, row, matrix[row, col], ha="center", va="center")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = make_data()
    train, test = split(data)
    metrics, out = evaluate(train, test)
    data.to_csv(args.out / "synthetic_tickets.csv", index=False)
    out.to_csv(args.out / "holdout_predictions.csv", index=False)
    metrics.to_csv(args.out / "metrics.csv")
    print(f"train={len(train)}, test={len(test)}, holdout scenarios={test.scenario.nunique()}")
    print(metrics.round(4).to_string())
    print(classification_report(out["label"], out["tfidf_logreg"], zero_division=0))
    draw(out).savefig(args.out / "confusion-matrix.png", dpi=150)


if __name__ == "__main__":
    main()
