from __future__ import annotations

import pytest
from run_pipeline import STAGES, selected_stages


def test_documented_stage_order() -> None:
    assert [stage.name for stage in STAGES] == [
        "classifier",
        "person-period",
        "wave6",
        "wave7",
        "imputation",
        "primary",
        "sensitivities",
        "outputs",
        "verify",
    ]


def test_stage_slice_is_inclusive() -> None:
    assert [stage.name for stage in selected_stages("primary", "outputs")] == [
        "primary",
        "sensitivities",
        "outputs",
    ]


def test_reverse_stage_slice_is_rejected() -> None:
    with pytest.raises(SystemExit):
        selected_stages("outputs", "classifier")
