"""Small multinomial naive Bayes demo: route a synthetic English support ticket."""
import math
import re
import sys
from collections import Counter

TRAIN = {
    "access": ["reset login password", "cannot login account", "account reset password"],
    "delivery": ["where is parcel", "shipment delayed", "delivery parcel tracking"],
    "billing": ["refund card payment", "billing invoice", "payment invoice refund"],
}


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def route(text):
    counts = {k: Counter(words(" ".join(rows))) for k, rows in TRAIN.items()}
    vocab = set().union(*counts.values())
    terms = [w for w in words(text) if w in vocab]
    if not terms:
        return None
    scores = {}
    for label, count in counts.items():
        prior = len(TRAIN[label]) / sum(map(len, TRAIN.values()))
        scores[label] = math.log(prior) + sum(
            math.log((count[w] + 1) / (sum(count.values()) + len(vocab)))
            for w in terms
        )
    a, b, *_ = sorted(scores, key=scores.get, reverse=True)
    return None if math.isclose(scores[a], scores[b]) else a


if __name__ == "__main__":
    if "--check" in sys.argv:
        for phrase, expected in [
            ("invoice needed", "billing"), ("password needed", "access"),
            ("parcel update", "delivery"), ("unseen punctuation!", None), ("", None)
        ]:
            assert route(phrase) == expected
        print("OK: five synthetic cases")
    else:
        print(route(" ".join(sys.argv[1:]) or "refund invoice") or "unclassified")
