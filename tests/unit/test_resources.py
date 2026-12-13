"""Every wave gpus_per_container * max_containers <= 10."""

from __future__ import annotations

import pytest

from kvport.resources import ResourceError, validate_plan, validate_wave

pytestmark = pytest.mark.cpu


def test_every_wave_at_most_10_gpus() -> None:
    units = validate_plan()
    assert max(units.values()) <= 10
    assert units["capture"] == 10
    assert units["residual_mlp"] == 10
    assert units["within_family"] == 6
    with pytest.raises(ResourceError):
        validate_wave({"gpus_per_container": 1, "max_containers": 11})
