# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests that the curvature solver always terminates."""

import math

import pytest
import torch

from alpamayo2_super.action_space import UnicycleAccelCurvatureActionSpace, utils


def _straight_drive(speed: float = 5.0, batch: int = 2) -> list[torch.Tensor]:
    """History and future positions and rotations for a constant-speed straight drive."""
    history = torch.zeros(batch, 16, 3)
    history[..., 0] = torch.arange(-15, 1) * 0.1 * speed
    future = torch.zeros(batch, 64, 3)
    future[..., 0] = torch.arange(1, 65) * 0.1 * speed
    eye = torch.eye(3)
    return [
        history,
        eye.expand(batch, 16, 3, 3).clone(),
        future,
        eye.expand(batch, 64, 3, 3).clone(),
    ]


@pytest.fixture
def limited_retries(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Fail instead of hanging if the factorization is retried without end."""
    calls: list[int] = []
    original = torch.linalg.cholesky

    def cholesky(matrix: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        if len(calls) > 60:
            pytest.fail("the solver keeps retrying")
        return original(matrix)

    monkeypatch.setattr(torch.linalg, "cholesky", cholesky)
    return calls


@pytest.mark.parametrize("bad_value", [math.nan, math.inf])
@pytest.mark.parametrize("tensor_index", [0, 2], ids=["history", "future"])
def test_non_finite_position_raises(
    limited_retries: list[int], bad_value: float, tensor_index: int
) -> None:
    inputs = _straight_drive()
    inputs[tensor_index][1, 8, 0] = bad_value

    with pytest.raises(ValueError, match="non-finite"):
        UnicycleAccelCurvatureActionSpace().traj_to_action(*inputs)


def test_finite_trajectory_round_trips(limited_retries: list[int]) -> None:
    space = UnicycleAccelCurvatureActionSpace()
    history_xyz, history_rot, future_xyz, future_rot = _straight_drive()

    action = space.traj_to_action(history_xyz, history_rot, future_xyz, future_rot)
    decoded_xyz, _ = space.action_to_traj(action, history_xyz, history_rot)

    assert torch.isfinite(action).all()
    assert torch.allclose(decoded_xyz, future_xyz, atol=0.05)


def test_singular_system_recovers_from_a_zero_ridge(limited_retries: list[int]) -> None:
    solution = utils.solve_xs_eq_y(torch.zeros(1, 8), torch.zeros(1, 8), ridge=0.0)

    assert torch.isfinite(solution).all()
    assert len(limited_retries) > 1
