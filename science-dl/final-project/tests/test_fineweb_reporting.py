"""Keep actual plateau stopping distinct from a matched-exposure reporting audit."""

from copy import deepcopy

import pytest

from report_fineweb_gates import audit_selection
from report_fineweb_initialization import selected_event


def test_final_selection_excludes_historical_parent_reload():
    events = [
        {"phase": "selected_reload", "channel": channel, "step": step}
        for step in (400, 956)
        for channel in ("lm", "downstream")
    ]
    item = {"events": events, "behavior": {"states": {"selected": {"step": 956}}}}
    assert selected_event(item, "lm")["step"] == 956
    assert selected_event(item, "downstream")["step"] == 956


def test_first_pass_can_recover_after_diagnostic_plateau():
    events = [
        {
            "phase": "training",
            "channel": "lm",
            "step": step,
            "metrics": {"token_mean_ce": ce},
        }
        for step, ce in [(0, 3.0), (100, 3.0), (200, 3.0), (300, 3.0), (400, 3.0), (500, 2.9)]
    ]
    exposure = {"optimizer_updates": 500, "valid_targets": 123}
    report = {
        "first_pass": True,
        "final_step": 500,
        "selection": {"step": 500, "token_mean_ce": 2.9},
        "planned_exposure": exposure,
        "actual_exposure": deepcopy(exposure),
        "stopping_state": {
            "lm_selection": {
                "rule": {"minimum_steps": 300, "patience": 3, "relative_delta": 0.001},
                "anchor": 2.9,
                "bad_measurements": 0,
                "last_step": 500,
                "last_ce": 2.9,
                "stopped": False,
            }
        },
    }
    assert audit_selection(report, events)["diagnostic_stop_steps"] == [300, 400]
    ordinary = deepcopy(report)
    ordinary["first_pass"] = False
    with pytest.raises(ValueError, match="patience/stopping"):
        audit_selection(ordinary, events)
    report["actual_exposure"]["valid_targets"] -= 1
    with pytest.raises(ValueError, match="exposure endpoint"):
        audit_selection(report, events)
