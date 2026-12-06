import pytest

from edgevoice.answer_check import check

LABELS = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]


def test_contains_any():
    spec = {"type": "contains_any", "values": ["Mark Zuckerberg"]}
    assert check("Facebook yashinzwe na Mark Zuckerberg.", spec) == {"correct": True, "format_ok": True}
    assert check("Yashinzwe na Zuckerberg.", spec)["correct"] is False


def test_last_number():
    spec = {"type": "last_number", "value": "50"}
    assert check("Imodoka: 5 x 4 = 20.\nAnswer: 50", spec) == {"correct": True, "format_ok": True}
    assert check("Igiteranyo ni $50.", spec) == {"correct": True, "format_ok": False}
    assert check("Answer: 45", spec) == {"correct": False, "format_ok": True}
    assert check("**Answer: 50.00**", spec) == {"correct": True, "format_ok": True}
    assert check("Nta mubare.", spec) == {"correct": False, "format_ok": False}


def test_choice_only():
    spec = {"type": "choice_only", "value": "2"}
    assert check("2", spec) == {"correct": True, "format_ok": True}
    assert check("(2)", spec) == {"correct": True, "format_ok": True}
    assert check("Igisubizo ni 2: Taizicheng", spec) == {"correct": True, "format_ok": False}
    assert check("3", spec)["correct"] is False


def test_label_only():
    spec = {"type": "label_only", "value": "health", "labels": LABELS}
    assert check("health", spec) == {"correct": True, "format_ok": True}
    assert check("**Health.**", spec) == {"correct": True, "format_ok": True}
    assert check("The topic is health.", spec) == {"correct": True, "format_ok": False}
    assert check("health or politics", spec) == {"correct": False, "format_ok": False}
    assert check("sports", spec) == {"correct": False, "format_ok": True}


def test_unknown_type():
    with pytest.raises(ValueError):
        check("x", {"type": "nope"})
