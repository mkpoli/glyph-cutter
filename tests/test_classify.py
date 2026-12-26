"""Tests for the classifier's class list."""

from __future__ import annotations

import json

import pytest

from glyph_cutter.classify import ClassifierError, classes_for, read_classes
from glyph_cutter.cut import tokens_of


def test_code_point_names_are_read_as_the_characters_tokens_hold(tmp_path) -> None:
    file = tmp_path / "classes.json"
    file.write_text(json.dumps({"classes": ["U+306E", "U+20BB7", "天", "other"]}), encoding="utf-8")
    classes = read_classes(file)
    assert classes == ["の", "\U00020bb7", "天", "other"]
    assert classes_for("classifier.onnx", ["U+306E", "other"]) == ["の", "other"]
    assert all(token.code_points <= set(classes) for token in tokens_of("の\U00020bb7天"))


@pytest.mark.parametrize("names", [["U+306E", "の"], ["U+FFFFFF"], ["U+D800"]])
def test_unusable_class_lists_are_refused(tmp_path, names) -> None:
    file = tmp_path / "classes.json"
    file.write_text(json.dumps(names), encoding="utf-8")
    with pytest.raises(ClassifierError):
        read_classes(file)
