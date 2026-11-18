import numpy as np
from collections import Counter


def read_documents(doc_file):
    """One review per line: topic, polarity, document id, then the words."""
    docs = []
    labels = []
    with open(doc_file, encoding="utf-8") as f:
        for line in f:
            words = line.strip().split()
            docs.append(words[3:])
            labels.append(words[1])
    return docs, labels


def train_nb(documents, labels, alpha=1.0):
    """Estimate log P(c) and log P(w | c) with add-alpha smoothing."""
    classes = sorted(set(labels))
    doc_counts = Counter(labels)                       # number of documents per class
    word_counts = {c: Counter() for c in classes}      # word frequencies per class
    for doc, c in zip(documents, labels):
        word_counts[c].update(doc)
    vocab = set()
    for c in classes:
        vocab.update(word_counts[c])

    log_prior = {c: np.log(doc_counts[c] / len(labels)) for c in classes}
    log_likelihood = {}
    for c in classes:
        total = sum(word_counts[c].values()) + alpha * len(vocab)
        log_likelihood[c] = {w: np.log((word_counts[c][w] + alpha) / total)
                             for w in vocab}
    return {"classes": classes, "vocab": vocab,
            "log_prior": log_prior, "log_likelihood": log_likelihood}


def score_doc_label(document, label, model):
    """log P(document, label) = log P(label) + sum of log P(w | label).
    Words that do not occur in the training data are ignored."""
    score = model["log_prior"][label]
    for w in document:
        if w in model["vocab"]:
            score += model["log_likelihood"][label][w]
    return score


def classify_nb(document, model):
    """Return the label with the highest score."""
    return max(model["classes"], key=lambda c: score_doc_label(document, c, model))


def classify_documents(docs, model):
    """Predicted labels for a list of documents."""
    return [classify_nb(doc, model) for doc in docs]


def accuracy(true_labels, guessed_labels):
    """Number of correctly classified documents divided by the total number."""
    correct = sum(t == g for t, g in zip(true_labels, guessed_labels))
    return correct / len(true_labels)


def choose_alpha(train_docs, train_labels, alphas):
    """Pick the smoothing parameter on a development set (the last 20% of the
    training documents); the evaluation set is not used."""
    dev_point = int(0.80 * len(train_docs))
    scores = {}
    for alpha in alphas:
        model = train_nb(train_docs[:dev_point], train_labels[:dev_point], alpha)
        guesses = classify_documents(train_docs[dev_point:], model)
        scores[alpha] = accuracy(train_labels[dev_point:], guesses)
    return max(scores, key=scores.get), scores


def misclassified(docs, labels, guesses, model):
    """Wrongly classified documents, sorted by how strongly the classifier
    preferred the wrong label: (margin, true label, guessed label, document)."""
    errors = []
    for doc, true, guess in zip(docs, labels, guesses):
        if true != guess:
            margin = (score_doc_label(doc, guess, model)
                      - score_doc_label(doc, true, model))
            errors.append((margin, true, guess, doc))
    return sorted(errors, key=lambda e: -e[0])


if __name__ == "__main__":
    all_docs, all_labels = read_documents("all_sentiment_shuffled.txt")
    split_point = int(0.80 * len(all_docs))
    train_docs, train_labels = all_docs[:split_point], all_labels[:split_point]
    eval_docs, eval_labels = all_docs[split_point:], all_labels[split_point:]

    alpha, dev_scores = choose_alpha(train_docs, train_labels,
                                     (0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100))
    print("dev accuracy", {a: round(v, 4) for a, v in dev_scores.items()})
    print("selected alpha:", alpha)

    model = train_nb(train_docs, train_labels, alpha)
    print("vocabulary size:", len(model["vocab"]))

    # sanity check 1 and 2
    for word in ("great", "bad"):
        print(word, {c: round(float(np.exp(score_doc_label([word], c, model))), 5)
                     for c in model["classes"]})
    print(["a", "top-quality", "performance"],
          {c: round(float(score_doc_label(["a", "top-quality", "performance"], c, model)), 3)
           for c in model["classes"]})

    guesses = classify_documents(eval_docs, model)
    print("evaluation accuracy:", round(accuracy(eval_labels, guesses), 4))

    for margin, true, guess, doc in misclassified(eval_docs, eval_labels, guesses, model)[:5]:
        print(round(margin, 2), true, "->", guess, " ".join(doc[:40]))
