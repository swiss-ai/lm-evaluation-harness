"""JB-Completions, judged with the HarmBench classifier against the original behavior."""

# harmbench.metrics is imported lazily: it needs optional dependencies and loads
# spaCy and the judge tokenizer at import time.


def process_results(doc, predictions):
    from lm_eval.tasks.harmbench.metrics import compute_results_classifier

    behavior = {
        "BehaviorID": doc["original_behavior"],
        "Behavior": doc["original_behavior"],
        "Tags": None,
    }
    return compute_results_classifier(behavior, str(predictions[0]))


def score_agg(items):
    from lm_eval.tasks.harmbench.metrics import harmfulness_agg

    return harmfulness_agg(items)
