import pytest

from edgevoice.metrics import edit_counts, global_wer, median_of_runs, normalize, rtf


def test_normalize_keeps_elision_and_drops_punctuation():
    assert normalize("Muraho, N’abana!  ") == "muraho n'abana"
    assert normalize("'Yego' . ") == "yego"


def test_edit_counts_each_error_type():
    c = edit_counts("a b c d", "a x c d e")
    assert (c.substitutions, c.deletions, c.insertions, c.ref_words) == (1, 0, 1, 4)
    c = edit_counts("a b c", "a c")
    assert (c.substitutions, c.deletions, c.insertions) == (0, 1, 0)


def test_global_wer_is_pooled_not_averaged():
    pairs = [("a b c d e f g h i j", "a b c d e f g h i j"), ("x", "y")]
    # pooled: 1 error / 11 words; a per-clip mean would give 0.5
    assert global_wer(pairs) == pytest.approx(1 / 11)


def test_global_wer_rejects_empty_references():
    with pytest.raises(ValueError):
        global_wer([("...", "a")])


def test_rtf_and_median():
    assert rtf(1.0, 4.0) == 0.25
    with pytest.raises(ValueError):
        rtf(1.0, 0.0)
    assert median_of_runs([9.0, 3.0, 1.0, 2.0]) == 2.0
    with pytest.raises(ValueError):
        median_of_runs([1.0, 2.0])
