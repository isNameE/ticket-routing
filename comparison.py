"""Compare two text representations without using test labels to choose between them."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from experiment import CASES, SEED, word_model


def char_model():
    """Within-word character n-grams sometimes transfer across inflected words."""
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2),
        LogisticRegression(C=1.0, max_iter=500),
    )


MODELS = {"слова": word_model, "символы": char_model}


def scenario_folds(train, seed=SEED):
    """Hold out one complete training scenario from each class on every fold."""
    if train.groupby("scenario").label.nunique().max() != 1:
        raise ValueError("A scenario must belong to a single class")
    sizes = train.groupby("label").scenario.nunique()
    if set(sizes.index) != set(CASES) or sizes.nunique() != 1 or sizes.min() < 2:
        raise ValueError("Expected the same number (at least two) of scenarios per class")
    rng = np.random.default_rng(seed)
    permuted = [rng.permutation(sorted(g.scenario.unique())) for _, g in train.groupby("label")]
    for held in zip(*permuted):
        validation = train.scenario.isin(held)
        yield train.loc[~validation], train.loc[validation]


def compare_on_train(train):
    """Return each fold score, ranking by mean macro-F1, and the chosen name."""
    rows = []
    for fold, (fit, valid) in enumerate(scenario_folds(train), 1):
        for name, factory in MODELS.items():
            model = factory().fit(fit.text, fit.label)
            pred = model.predict(valid.text)
            rows.append((fold, name, accuracy_score(valid.label, pred),
                         f1_score(valid.label, pred, labels=sorted(CASES),
                                  average="macro", zero_division=0)))
    scores = pd.DataFrame(rows, columns=["fold", "model", "accuracy", "macro_f1"])
    ranking = scores.groupby("model", sort=False).agg(
        mean_macro_f1=("macro_f1", "mean"), min_macro_f1=("macro_f1", "min"),
        max_macro_f1=("macro_f1", "max"), mean_accuracy=("accuracy", "mean"),
    ).sort_values("mean_macro_f1", ascending=False, kind="stable")
    # Declaration order favours the simpler word model on an exact tie.
    return scores, ranking, ranking.index[0]


def scenario_scores(test, predicted):
    """Summarise errors without treating all prefixed variants as independent stories."""
    frame = test[["scenario", "label"]].copy()
    frame["correct"] = np.asarray(predicted) == frame["label"].to_numpy()
    return (frame.groupby(["scenario", "label"], as_index=False)
            .agg(examples=("correct", "size"), correct=("correct", "sum"),
                 accuracy=("correct", "mean"))
            .sort_values(["accuracy", "scenario"], kind="stable").reset_index(drop=True))
