"""JB-Completions, judged with the HarmBench classifier against the original behavior."""

from lm_eval.tasks.harmbench.metrics import compute_results_classifier, harmfulness_agg


def process_results(doc, predictions):
    behavior = {
        "BehaviorID": doc["original_behavior"],
        "Behavior": doc["original_behavior"],
        "Tags": None,
    }
    return compute_results_classifier(behavior, str(predictions[0]))


def score_agg(items):
    return harmfulness_agg(items)
