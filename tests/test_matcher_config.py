"""
tests/test_matcher_config.py
============================
Dashboard-tunable matcher parameters: validation, overrides, and that the
values really reach the matcher instances.
"""
from __future__ import annotations

import pytest

from api.services import matcher_config, registration


@pytest.fixture(autouse=True)
def isolated_overrides(tmp_path, monkeypatch):
    path = tmp_path / "matchers.local.yaml"
    monkeypatch.setattr(matcher_config, "OVERRIDES_PATH", path)
    registration._instances.clear()
    yield path
    registration._instances.clear()


def test_defaults_come_from_matchers_yaml():
    values = matcher_config.get_params()["values"]
    assert values["sift"]["lowe_ratio"] == 0.75
    assert values["sift"]["keypoint_budget"] == 2000
    assert values["rift2"]["num_scales"] == 4


def test_update_writes_overrides_only(isolated_overrides):
    before = matcher_config.CONFIG_PATH.read_text()
    matcher_config.update_params({"sift": {"lowe_ratio": 0.8, "keypoint_budget": 1200}})
    assert matcher_config.CONFIG_PATH.read_text() == before
    assert isolated_overrides.exists()
    values = matcher_config.get_params()["values"]
    assert values["sift"] == {"lowe_ratio": 0.8, "keypoint_budget": 1200}


@pytest.mark.parametrize(
    "updates",
    [
        {"sift": {"lowe_ratio": 2.0}},
        {"sift": {"keypoint_budget": 12.5}},
        {"sift": {"unknown": 1}},
        {"nope": {"x": 1}},
        {"sift": {"lowe_ratio": "0.8"}},
        {"crater": {"yolo_weights": "/etc/passwd"}},
    ],
)
def test_invalid_updates_are_rejected_without_writing(updates, isolated_overrides):
    with pytest.raises(matcher_config.ConfigValidationError):
        matcher_config.update_params(updates)
    assert not isolated_overrides.exists()


def test_reset_drops_overrides():
    matcher_config.update_params({"sift": {"lowe_ratio": 0.6}})
    assert matcher_config.reset_params()["values"]["sift"]["lowe_ratio"] == 0.75


def test_matchers_are_rebuilt_with_new_values():
    first = registration.get_matcher("sift")
    assert first.ratio_thresh == 0.75
    assert first.num_keypoints == 2000
    matcher_config.update_params({"sift": {"lowe_ratio": 0.62, "keypoint_budget": 900}})
    second = registration.get_matcher("sift")
    assert second is not first
    assert second.ratio_thresh == 0.62
    assert second.num_keypoints == 900
    assert registration.get_matcher("sift") is second
