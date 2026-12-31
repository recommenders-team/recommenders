# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import pytest
import numpy as np
from scipy import sparse

from recommenders.utils.python_utils import (
    exponential_decay,
    cosine_similarity,
    inclusion_index,
    jaccard,
    lift,
    lexicographers_mutual_information,
    get_top_k_scored_items,
    binarize,
    rescale,
)

TOL = 0.0001


@pytest.fixture
def target_matrices(scope="module"):
    J1 = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.33333], [0.5, 0.33333, 1.0]])
    J2 = np.array(
        [
            [1.0, 0.0, 0.0, 0.2],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.5],
            [0.2, 0.0, 0.5, 1.0],
        ]
    )
    L1 = np.array([[1.0, 0.0, 0.5], [0.0, 0.5, 0.25], [0.5, 0.25, 0.5]])
    L2 = np.array(
        [
            [0.5, 0.0, 0.0, 0.125],
            [0.0, 0.33333, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.25],
            [0.125, 0.0, 0.25, 0.25],
        ]
    )
    return {
        "jaccard1": pytest.approx(J1, TOL),
        "jaccard2": pytest.approx(J2, TOL),
        "lift1": pytest.approx(L1, TOL),
        "lift2": pytest.approx(L2, TOL),
    }


@pytest.fixture(scope="module")
def cooccurrence1():
    return np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 1.0], [1.0, 1.0, 2.0]])


@pytest.fixture(scope="module")
def cooccurrence2():
    return np.array(
        [
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 2.0],
            [1.0, 0.0, 2.0, 4.0],
        ]
    )


@pytest.fixture(scope="module")
def scores():
    return np.array([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [1, 5, 3, 4, 2]])


def test_python_jaccard(cooccurrence1, cooccurrence2, target_matrices):
    J1 = jaccard(cooccurrence1)
    assert type(J1) == np.ndarray
    assert J1 == target_matrices["jaccard1"]

    J2 = jaccard(cooccurrence2)
    assert type(J2) == np.ndarray
    assert J2 == target_matrices["jaccard2"]


def test_python_lift(cooccurrence1, cooccurrence2, target_matrices):
    L1 = lift(cooccurrence1)
    assert type(L1) == np.ndarray
    assert L1 == target_matrices["lift1"]

    L2 = lift(cooccurrence2)
    assert type(L2) == np.ndarray
    assert L2 == target_matrices["lift2"]


@pytest.mark.parametrize(
    "dtype, count", [(np.uint8, 200), (np.int32, 50000), (np.int64, 4000000000)]
)
@pytest.mark.parametrize("as_sparse", [False, True])
@pytest.mark.parametrize("metric", [cosine_similarity, inclusion_index, jaccard, lift])
def test_similarity_normalization_does_not_overflow_integer_counts(
    dtype, count, as_sparse, metric
):
    values = np.array([[count, count // 2], [count // 2, count]], dtype=dtype)
    data = sparse.csr_matrix(values) if as_sparse else values.copy()
    if metric is jaccard:
        expected = [[1, 1 / 3], [1 / 3, 1]]
    elif metric is lift:
        expected = np.array([[1, 0.5], [0.5, 1]]) / count
    else:
        expected = [[1, 0.5], [0.5, 1]]

    result = metric(data)

    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(data.toarray() if as_sparse else data, values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", [cosine_similarity, inclusion_index, jaccard, lift])
def test_floating_count_precision_is_unchanged(dtype, metric):
    values = np.array([[4, 2], [2, 4]], dtype=dtype)
    result = metric(values)
    assert result.dtype == values.dtype


def test_python_lexicographers_mutual_information(cooccurrence1):
    # C_ij * log2(n_items * C_ij / (C_ii * C_jj)), and 0 for pairs that never co-occur
    expected = np.array(
        [
            [1.58496, 0.0, 0.58496],
            [0.0, 1.16993, -0.41504],
            [0.58496, -0.41504, 1.16993],
        ]
    )
    for cooccurrence in (cooccurrence1, sparse.csr_matrix(cooccurrence1)):
        lmi = lexicographers_mutual_information(cooccurrence)
        assert type(lmi) == np.ndarray
        assert lmi == pytest.approx(expected, TOL)


def test_exponential_decay():
    values = np.array([1, 2, 3, 4, 5, 6])
    expected = np.array([0.25, 0.35355339, 0.5, 0.70710678, 1.0, 1.0])
    actual = exponential_decay(value=values, max_val=5, half_life=2)
    assert np.allclose(actual, expected, atol=TOL)


def test_get_top_k_scored_items(scores):
    top_items, top_scores = get_top_k_scored_items(
        scores=scores, top_k=3, sort_top_k=True
    )

    assert np.array_equal(top_items, np.array([[4, 3, 2], [0, 1, 2], [1, 3, 2]]))
    assert np.array_equal(top_scores, np.array([[5, 4, 3], [5, 4, 3], [5, 4, 3]]))


@pytest.mark.parametrize("top_k", [0, -1])
@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("sort_top_k", [False, True])
def test_get_top_k_scored_items_invalid_k(scores, top_k, sparse_input, sort_top_k):
    if sparse_input:
        scores = sparse.csr_matrix(scores)
    with pytest.raises(ValueError, match=f"top_k must be at least 1, got {top_k}"):
        get_top_k_scored_items(scores, top_k, sort_top_k)


@pytest.mark.parametrize("top_k", [1, 2, 5, 7])
def test_get_top_k_scored_items_positive_k(scores, top_k):
    indices, values = get_top_k_scored_items(scores, top_k, sort_top_k=True)
    expected = np.argsort(-scores, axis=1)[:, : min(top_k, scores.shape[1])]
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_array_equal(values, np.take_along_axis(scores, expected, axis=1))


@pytest.mark.parametrize("shape", [(2, 0), (0, 3), (0, 0)])
@pytest.mark.parametrize("sort_top_k", [False, True])
def test_get_top_k_scored_items_empty_axes(shape, sort_top_k):
    scores = np.empty(shape, dtype=np.float32)
    indices, values = get_top_k_scored_items(scores, top_k=2, sort_top_k=sort_top_k)
    assert indices.shape == values.shape == (shape[0], min(2, shape[1]))
    assert indices.dtype.kind in "iu"
    assert values.dtype == scores.dtype


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8, np.uint64, np.bool_])
@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("top_k", [2, 3])
def test_get_top_k_scored_items_orders_integer_and_boolean_scores(
    dtype, sparse_input, top_k
):
    if dtype is np.bool_:
        scores = np.array([[False, True, True], [True, False, False]], dtype=dtype)
    else:
        bounds = np.iinfo(dtype)
        scores = np.array(
            [[bounds.min, bounds.max, 1], [bounds.max - 1, bounds.min, bounds.max]],
            dtype=dtype,
        )

    # Use Python's value-based sort as an independent oracle; negating fixed-width
    # integer arrays can wrap, and a floating cast loses uint64 precision.
    expected = np.array(
        [sorted(row.tolist(), reverse=True)[:top_k] for row in scores], dtype=dtype
    )
    data = sparse.csr_matrix(scores) if sparse_input else scores.copy()
    indices, values = get_top_k_scored_items(data, top_k, sort_top_k=True)

    assert values.dtype == scores.dtype
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(
        np.take_along_axis(scores, indices, axis=1), expected
    )
    np.testing.assert_array_equal(data.toarray() if sparse_input else data, scores)


def test_binarize():
    data = np.array([[2, 7, 0], [8, 2, 9], [9, 9, 4]])
    threshold = 3
    expected = np.array([[0, 1, 0], [1, 0, 1], [1, 1, 1]])
    assert np.array_equal(binarize(data, threshold), expected)


def test_rescale(scores):
    expected = np.array(
        [[0, 0.25, 0.5, 0.75, 1], [1, 0.75, 0.5, 0.25, 0], [0, 1, 0.5, 0.75, 0.25]]
    )
    assert np.allclose(expected, rescale(scores, 0, 1))

    expected = np.array([[3, 5, 7, 9, 11.0], [11, 9, 7, 5, 3], [3, 11, 7, 9, 5]])
    assert np.allclose(expected, rescale(scores, 1, 11, 0, 5))

    expected = np.array(
        [
            [0, 0.2, 0.4, 0.6, 0.8],
            [0.625, 0.5, 0.375, 0.25, 0.125],
            [0, 1, 0.5, 0.75, 0.25],
        ]
    )
    data_min = np.tile(np.array([1, 0, 1])[:, np.newaxis], scores.shape[1])
    data_max = np.tile(np.array([6, 8, 5])[:, np.newaxis], scores.shape[1])
    assert np.allclose(expected, rescale(scores, 0, 1, data_min, data_max))
