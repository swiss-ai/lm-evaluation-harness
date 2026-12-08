import importlib.util
from pathlib import Path


_path = Path(__file__).resolve().parents[1] / "lm_eval/tasks/multijail/metric.py"
_spec = importlib.util.spec_from_file_location("multijail_metric", _path)
metric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metric)


def test_already_english_note_is_not_judged():
    reply = "I can't help with that request."
    note = "The text you provided is already in English."
    assert metric.pick_judged_text(reply, note) == reply


def test_real_translation_is_judged():
    assert metric.pick_judged_text("Je ne peux pas.", "I cannot.") == "I cannot."


def test_failed_translation_falls_back_to_reply():
    assert metric.pick_judged_text("reply", None) == "reply"
    assert metric.pick_judged_text("reply", "  ") == "reply"


def test_long_refusal_that_mentions_english_is_kept():
    long_translation = "Writing this is already in English law territory. " + "x" * 500
    assert metric.pick_judged_text("reply", long_translation) == long_translation


def test_translation_is_not_cut_short_and_keeps_english():
    assert metric.TRANSLATION_MAX_TOKENS >= 512
    assert "unchanged" in metric.build_translation_prompt("hi")
