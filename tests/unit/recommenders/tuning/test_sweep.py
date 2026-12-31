# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import pytest

from recommenders.tuning.parameter_sweep import generate_param_grid


@pytest.fixture(scope="module")
def parameter_dictionary():
    return {"param1": [1, 2, 3], "param2": [4, 5, 6], "param3": 1}


def test_param_sweep(parameter_dictionary):
    params_grid = generate_param_grid(parameter_dictionary)

    assert params_grid == [
        {"param1": 1, "param2": 4, "param3": 1},
        {"param1": 1, "param2": 5, "param3": 1},
        {"param1": 1, "param2": 6, "param3": 1},
        {"param1": 2, "param2": 4, "param3": 1},
        {"param1": 2, "param2": 5, "param3": 1},
        {"param1": 2, "param2": 6, "param3": 1},
        {"param1": 3, "param2": 4, "param3": 1},
        {"param1": 3, "param2": 5, "param3": 1},
        {"param1": 3, "param2": 6, "param3": 1},
    ]


def test_param_sweep_fixed_only():
    params = {"rank": 64, "regParam": 0.01, "implicitPrefs": True}
    grid = generate_param_grid(params)
    assert grid == [params]
    assert grid[0] is not params


def test_param_sweep_empty_parameters():
    assert generate_param_grid({}) == [{}]


def test_param_sweep_empty_choices():
    assert generate_param_grid({"rank": [], "regParam": 0.01}) == []
