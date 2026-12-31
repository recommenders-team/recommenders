# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import os
import json
import pytest
import itertools
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from recommenders.utils.constants import DEFAULT_PREDICTION_COL
from recommenders.models.sar import SAR


def test_init(header):
    model = SAR(similarity_type="jaccard", **header)

    assert model.col_user == "UserId"
    assert model.col_item == "MovieId"
    assert model.col_rating == "Rating"
    assert model.col_timestamp == "Timestamp"
    assert model.col_prediction == "prediction"
    assert model.similarity_type == "jaccard"
    assert model.time_decay_half_life == 2592000
    assert model.time_decay_flag is False
    assert model.time_now is None
    assert model.threshold == 1


@pytest.mark.parametrize(
    "similarity_type, timedecay_formula", [("jaccard", False), ("lift", True)]
)
def test_fit(similarity_type, timedecay_formula, train_test_dummy_timestamp, header):
    model = SAR(
        similarity_type=similarity_type, timedecay_formula=timedecay_formula, **header
    )
    trainset, testset = train_test_dummy_timestamp
    model.fit(trainset)


@pytest.mark.parametrize(
    "similarity_type, timedecay_formula", [("jaccard", False), ("lift", True)]
)
def test_predict(
    similarity_type, timedecay_formula, train_test_dummy_timestamp, header
):
    model = SAR(
        similarity_type=similarity_type, timedecay_formula=timedecay_formula, **header
    )
    trainset, testset = train_test_dummy_timestamp
    model.fit(trainset)
    preds = model.predict(testset)

    assert len(preds) == 2
    assert isinstance(preds, pd.DataFrame) is True
    assert preds[header["col_user"]].dtype == trainset[header["col_user"]].dtype
    assert preds[header["col_item"]].dtype == trainset[header["col_item"]].dtype
    assert preds[DEFAULT_PREDICTION_COL].dtype == trainset[header["col_rating"]].dtype


def test_predict_all_items(train_test_dummy_timestamp, header):
    model = SAR(**header)
    trainset, _ = train_test_dummy_timestamp
    model.fit(trainset)

    user_items = itertools.product(
        trainset[header["col_user"]].unique(), trainset[header["col_item"]].unique()
    )
    testset = pd.DataFrame(user_items, columns=[header["col_user"], header["col_item"]])
    preds = model.predict(testset)

    assert len(preds) == len(testset)
    assert isinstance(preds, pd.DataFrame)
    assert preds[header["col_user"]].dtype == trainset[header["col_user"]].dtype
    assert preds[header["col_item"]].dtype == trainset[header["col_item"]].dtype
    assert preds[DEFAULT_PREDICTION_COL].dtype == trainset[header["col_rating"]].dtype


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(
    "pairs",
    [
        [(3, 1), (1, 3), (2, 2), (1, 1)],  # users in a different order than in training
        [(3, 1), (3, 2)],  # only one of the users
        [(3, 1), (2, 99), (3, 99)],  # some of the users and an unseen item
    ],
)
def test_predict_matches_user_scores(header, normalize, pairs):
    train = pd.DataFrame(
        [(1, 1, 5.0), (1, 2, 3.0), (2, 2, 4.0), (2, 3, 1.0), (3, 3, 2.0), (3, 4, 5.0)],
        columns=[header["col_user"], header["col_item"], header["col_rating"]],
    )
    model = SAR(normalize=normalize, **header)
    model.fit(train)
    test = pd.DataFrame(pairs, columns=[header["col_user"], header["col_item"]])

    # all users in training order, so that row i holds the scores of user i
    scores = model.score(train)
    expected = [
        scores[model.user2index[user], model.item2index[item]] if item != 99 else 0.0
        for user, item in pairs
    ]
    np.testing.assert_allclose(model.predict(test)[DEFAULT_PREDICTION_COL], expected)


def _expected_lexicographers_mi(sar_settings, threshold):
    """Element-wise C_ij * log2(n_items * C_ij / (C_ii * C_jj)) from the stored
    co-occurrence counts, with 0 for item pairs that never co-occur."""
    counts = pd.read_csv(
        sar_settings["FILE_DIR"] + "sim_count" + str(threshold) + ".csv", index_col=0
    ).astype("float64")
    c = counts.values
    diag = np.diag(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        lmi = np.where(c > 0, c * np.log2(c.shape[0] * c / np.outer(diag, diag)), 0.0)
    return pd.DataFrame(lmi, index=counts.index, columns=counts.columns)


@pytest.mark.parametrize(
    "threshold,similarity_type,file",
    [
        (1, "cooccurrence", "count"),
        (1, "cosine", "cos"),
        (1, "inclusion index", "incl"),
        (1, "jaccard", "jac"),
        (1, "lexicographers mutual information", "lex"),
        (1, "lift", "lift"),
        (1, "mutual information", "mi"),
        (3, "cooccurrence", "count"),
        (3, "cosine", "cos"),
        (3, "inclusion index", "incl"),
        (3, "jaccard", "jac"),
        (3, "lexicographers mutual information", "lex"),
        (3, "lift", "lift"),
        (3, "mutual information", "mi"),
    ],
)
def test_sar_item_similarity(
    threshold, similarity_type, file, demo_usage_data, sar_settings, header
):

    model = SAR(
        similarity_type=similarity_type,
        timedecay_formula=False,
        time_decay_coefficient=30,
        threshold=threshold,
        **header
    )

    # Remove duplicates
    demo_usage_data = demo_usage_data.sort_values(
        header["col_timestamp"], ascending=False
    )
    demo_usage_data = demo_usage_data.drop_duplicates(
        [header["col_user"], header["col_item"]], keep="first"
    )

    model.fit(demo_usage_data)

    true_item_similarity = pd.read_csv(
        sar_settings["FILE_DIR"] + "sim_" + file + str(threshold) + ".csv", index_col=0
    )
    if similarity_type == "lexicographers mutual information":
        # The stored sim_lex files hold the matrix product of the co-occurrence and
        # mutual information matrices, so derive the expected values instead
        true_item_similarity = _expected_lexicographers_mi(sar_settings, threshold)
    item2index = pd.Series(model.item2index)
    index = item2index[true_item_similarity.index]
    columns = item2index[true_item_similarity.columns]

    if similarity_type == "cooccurrence":
        test_item_similarity = pd.DataFrame(model.item_similarity.todense())
        test_item_similarity = test_item_similarity.reindex(
            index=index, columns=columns
        )
        assert np.array_equal(
            true_item_similarity.astype("float64"),
            test_item_similarity.astype("float64"),
        )
    else:
        test_item_similarity = pd.DataFrame(model.item_similarity)
        test_item_similarity = test_item_similarity.reindex(
            index=index, columns=columns
        )
        assert np.allclose(
            true_item_similarity.astype("float64"),
            test_item_similarity.astype("float64"),
            atol=sar_settings["ATOL"],
        )


def test_user_affinity(demo_usage_data, sar_settings, header):
    time_now = demo_usage_data[header["col_timestamp"]].max()
    model = SAR(
        similarity_type="cooccurrence",
        timedecay_formula=True,
        time_decay_coefficient=30,
        time_now=time_now,
        **header
    )
    model.fit(demo_usage_data)

    true_user_affinity = pd.read_csv(
        sar_settings["FILE_DIR"] + "user_aff.csv", index_col=0
    )
    sar_user_affinity = (
        model.user_affinity[
            model.user2index[sar_settings["TEST_USER_ID"]],
            pd.Series(model.item2index)[true_user_affinity.columns],
        ]
        .toarray()
        .flatten()
    )
    assert np.allclose(
        true_user_affinity.astype("float64"),
        sar_user_affinity.astype("float64"),
        atol=sar_settings["ATOL"],
    )

    # Set time_now to 60 days later
    two_months = 2 * 30 * (24 * 60 * 60)
    model = SAR(
        similarity_type="cooccurrence",
        timedecay_formula=True,
        time_decay_coefficient=30,
        time_now=demo_usage_data[header["col_timestamp"]].max() + two_months,
        **header
    )
    model.fit(demo_usage_data)

    true_user_affinity = pd.read_csv(
        sar_settings["FILE_DIR"] + "user_aff_2_months_later.csv", index_col=0
    )
    sar_user_affinity = (
        model.user_affinity[
            model.user2index[sar_settings["TEST_USER_ID"]],
            pd.Series(model.item2index)[true_user_affinity.columns],
        ]
        .toarray()
        .flatten()
    )
    assert np.allclose(
        true_user_affinity.astype("float64"),
        sar_user_affinity.astype("float64"),
        atol=sar_settings["ATOL"],
    )


@pytest.mark.parametrize(
    "threshold,similarity_type,file",
    [
        (3, "cooccurrence", "count"),
        (3, "cosine", "cos"),
        (3, "inclusion index", "incl"),
        (3, "jaccard", "jac"),
        (3, "lexicographers mutual information", "lex"),
        (3, "lift", "lift"),
        (3, "mutual information", "mi"),
    ],
)
def test_recommend_k_items(
    threshold, similarity_type, file, header, sar_settings, demo_usage_data
):
    time_now = demo_usage_data[header["col_timestamp"]].max()
    model = SAR(
        similarity_type=similarity_type,
        timedecay_formula=True,
        time_decay_coefficient=30,
        time_now=time_now,
        threshold=threshold,
        **header
    )
    model.fit(demo_usage_data)

    true_userpred = pd.read_csv(
        sar_settings["FILE_DIR"] + "userpred_" + file + str(threshold) + ".csv",
        index_col=0,
    )
    test_results = model.recommend_k_items(
        demo_usage_data[
            demo_usage_data[header["col_user"]] == sar_settings["TEST_USER_ID"]
        ],
        top_k=10,
        sort_top_k=True,
        remove_seen=True,
    )

    if similarity_type == "lexicographers mutual information":
        # userpred_lex3.csv is empty: with the matrix-product similarity every
        # score was -inf. Check the scores against the expected similarity instead.
        similarity = _expected_lexicographers_mi(sar_settings, threshold)
        affinity = model.user_affinity[
            model.user2index[sar_settings["TEST_USER_ID"]],
            pd.Series(model.item2index)[similarity.index],
        ].toarray()
        scores = pd.Series(affinity.dot(similarity.values).ravel(), similarity.columns)
        seen = demo_usage_data.loc[
            demo_usage_data[header["col_user"]] == sar_settings["TEST_USER_ID"],
            header["col_item"],
        ]
        scores = scores.drop(seen)
        assert np.allclose(
            test_results[DEFAULT_PREDICTION_COL],
            scores[test_results[header["col_item"]]],
            atol=sar_settings["ATOL"],
        )
        assert np.allclose(
            test_results[DEFAULT_PREDICTION_COL],
            scores.sort_values(ascending=False).iloc[:10],
            atol=sar_settings["ATOL"],
        )
    elif true_userpred.shape[0] == 0:
        assert test_results.shape[0] == 0
    else:
        pd.testing.assert_frame_equal(
            test_results, true_userpred, atol=sar_settings["ATOL"]
        )


def test_get_item_based_topk(header, pandas_dummy):
    sar = SAR(**header)
    sar.fit(pandas_dummy)

    # test with just items provided
    expected = pd.DataFrame(
        dict(UserId=[0, 0, 0], MovieId=[8, 7, 6], prediction=[2.0, 2.0, 2.0])
    )
    items = pd.DataFrame({header["col_item"]: [1, 5, 10]})
    actual = sar.get_item_based_topk(items, top_k=3)
    assert_frame_equal(expected, actual, check_dtype=False)

    # test with items and users
    expected = pd.DataFrame(
        dict(
            UserId=[100, 100, 100, 1, 1, 1],
            MovieId=[8, 7, 6, 4, 3, 10],
            prediction=[2.0, 2.0, 2.0, 2.0, 2.0, 1.0],
        )
    )
    items = pd.DataFrame(
        {
            header["col_user"]: [100, 100, 1, 100, 1, 1],
            header["col_item"]: [1, 5, 1, 10, 2, 6],
        }
    )
    actual = sar.get_item_based_topk(items, top_k=3, sort_top_k=True)
    assert_frame_equal(expected, actual, check_dtype=False)

    # test with items, users, and ratings
    expected = pd.DataFrame(
        dict(
            UserId=[100, 100, 100, 1, 1, 1],
            MovieId=[2, 4, 3, 4, 3, 10],
            prediction=[5.0, 5.0, 5.0, 8.0, 8.0, 4.0],
        )
    ).set_index(["UserId", "MovieId"])
    items = pd.DataFrame(
        {
            header["col_user"]: [100, 100, 1, 100, 1, 1],
            header["col_item"]: [1, 5, 1, 10, 2, 6],
            header["col_rating"]: [5, 1, 3, 1, 5, 4],
        }
    )
    actual = sar.get_item_based_topk(items, top_k=3).set_index(["UserId", "MovieId"])
    assert_frame_equal(expected, actual, check_like=True)


def test_get_popularity_based_topk(header):
    train_df = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4],
            header["col_item"]: [1, 4, 2, 1, 5, 4, 1, 4, 6, 3, 2, 4],
            header["col_rating"]: [1, 2, 3, 1, 2, 3, 1, 2, 3, 3, 3, 1],
        }
    )

    sar = SAR(**header)
    sar.fit(train_df)

    expected = pd.DataFrame(dict(MovieId=[4, 1, 2], prediction=[4, 3, 2]))
    actual = sar.get_popularity_based_topk(top_k=3, sort_top_k=True)
    assert_frame_equal(expected, actual)

    # get most popular users
    expected = pd.DataFrame(dict(UserId=[3, 2, 1], prediction=[5, 4, 2]))
    actual = sar.get_popularity_based_topk(top_k=3, sort_top_k=True, items=False)
    assert_frame_equal(expected, actual)


def test_get_normalized_scores(header):
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 1, 1, 2, 2, 2, 2],
            header["col_item"]: [1, 2, 3, 4, 1, 5, 6, 7],
            header["col_rating"]: [3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 5.0],
            header["col_timestamp"]: [1, 20, 30, 400, 50, 60, 70, 800],
        }
    )
    test = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 1, 2, 2, 2],
            header["col_item"]: [5, 6, 7, 2, 3, 4],
            header["col_rating"]: [2.0, 1.0, 5.0, 3.0, 4.0, 5.0],
        }
    )

    model = SAR(**header, timedecay_formula=True, normalize=True)
    model.fit(train)
    actual = model.score(test, remove_seen=True)
    expected = np.array(
        [
            [-np.inf, -np.inf, -np.inf, -np.inf, 1.23512374, 1.23512374, 1.23512374],
            [-np.inf, 1.23512374, 1.23512374, 1.23512374, -np.inf, -np.inf, -np.inf],
        ]
    )
    assert actual.shape == (2, 7)
    assert isinstance(actual, np.ndarray)
    assert np.isclose(expected, np.asarray(actual)).all()

    actual = model.score(test)
    expected = np.array(
        [
            [
                3.11754872,
                4.29408577,
                4.29408577,
                4.29408577,
                1.23512374,
                1.23512374,
                1.23512374,
            ],
            [
                2.5293308,
                1.23511758,
                1.23511758,
                1.23511758,
                3.11767458,
                3.11767458,
                3.11767458,
            ],
        ]
    )

    assert actual.shape == (2, 7)
    assert isinstance(actual, np.ndarray) is True
    assert np.isclose(expected, np.asarray(actual)).all()


def test_match_similarity_type_from_json_file(header):
    # store parameters in json
    params_str = json.dumps({"similarity_type": "lift"})
    # load parameters in json
    params = json.loads(params_str)

    params.update(header)

    model = SAR(**params)

    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 1, 1, 2, 2, 2, 2],
            header["col_item"]: [1, 2, 3, 4, 1, 5, 6, 7],
            header["col_rating"]: [3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 5.0],
            header["col_timestamp"]: [1, 20, 30, 400, 50, 60, 70, 800],
        }
    )

    # make sure fit still works when similarity type is loaded from a json file
    model.fit(train)


def test_dataset_with_duplicates(header):
    model = SAR(**header)
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 2, 2, 2],
            header["col_item"]: [1, 2, 1, 2, 2],
            header["col_rating"]: [3.0, 4.0, 3.0, 4.0, 4.0],
        }
    )
    with pytest.raises(ValueError):
        model.fit(train)


def test_get_topk_most_similar_users(header):
    model = SAR(**header)
    # 1, 2, and 4 used the same items, but 1 and 2 have the same ratings also
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 2, 2, 3, 3, 3, 3, 4, 4],
            header["col_item"]: [1, 2, 1, 2, 3, 4, 5, 6, 1, 2],
            header["col_rating"]: [3.0, 4.0, 3.0, 4.0, 3.0, 2.0, 1.0, 5.0, 5.0, 1.0],
        }
    )
    model.fit(train)

    similar_users = model.get_topk_most_similar_users(user=1, top_k=1)
    expected = pd.DataFrame(dict(UserId=[2], prediction=[25.0]))
    assert_frame_equal(expected, similar_users)

    similar_users = model.get_topk_most_similar_users(user=2, top_k=1)
    expected = pd.DataFrame(dict(UserId=[1], prediction=[25.0]))
    assert_frame_equal(expected, similar_users)

    similar_users = model.get_topk_most_similar_users(user=1, top_k=2)
    expected = pd.DataFrame(dict(UserId=[2, 4], prediction=[25.0, 19.0]))
    assert_frame_equal(expected, similar_users)


@pytest.mark.parametrize("similarity_type", ["jaccard", "cooccurrence", "lift"])
def test_top_k_methods_with_integer_ratings(header, similarity_type):
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 2, 2, 3, 3, 3, 3, 4, 4],
            header["col_item"]: [1, 2, 1, 2, 3, 4, 5, 6, 1, 2],
            header["col_rating"]: [3, 4, 3, 4, 3, 2, 1, 5, 5, 1],
        }
    )
    float_train = train.astype({header["col_rating"]: float})
    model = SAR(similarity_type=similarity_type, **header)
    model.fit(train)
    float_model = SAR(similarity_type=similarity_type, **header)
    float_model.fit(float_train)

    similar_users = model.get_topk_most_similar_users(user=1, top_k=2)
    expected = pd.DataFrame(dict(UserId=[2, 4], prediction=[25.0, 19.0]))
    assert_frame_equal(expected, similar_users)

    # Two items of user 3, with their ratings and without
    seeds, float_seeds = train.iloc[4:6], float_train.iloc[4:6]
    for columns in (
        [header["col_item"], header["col_rating"]],
        [header["col_item"]],
    ):
        similar_items = model.get_item_based_topk(seeds[columns], top_k=2)
        assert set(similar_items[header["col_item"]]) == {5, 6}
        assert_frame_equal(
            float_model.get_item_based_topk(float_seeds[columns], top_k=2),
            similar_items,
        )


def test_item_frequencies(header):
    model = SAR(**header)
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 2, 2, 3, 3, 3, 3, 4, 4],
            header["col_item"]: [1, 2, 1, 3, 3, 4, 5, 6, 1, 2],
            header["col_rating"]: [3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 5.0, 1.0, 1.0],
        }
    )
    model.fit(train)
    assert model.item_frequencies[0] == 3


def test_user_frequencies(header):
    model = SAR(**header)
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 2, 2, 3, 3, 3, 3, 4, 4],
            header["col_item"]: [1, 2, 1, 3, 3, 4, 5, 6, 1, 2],
            header["col_rating"]: [3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 5.0, 1.0, 1.0],
        }
    )
    model.fit(train)
    # run this method once so that user frequencies are calculated
    model.get_popularity_based_topk(items=False)
    assert model.user_frequencies[0] == 2


def _make_frame(header, users, items):
    return pd.DataFrame(
        {
            header["col_user"]: users,
            header["col_item"]: items,
            header["col_rating"]: [1.0] * len(users),
        }
    )


@pytest.mark.parametrize(
    "replacement_users, replacement_items",
    [
        (["u2", "u2"], ["c", "d"]),  # new users and new items
        (["u1", "u1"], ["c", "d"]),  # new items only
        (["u2", "u2"], ["a", "b"]),  # new users only
        (["u1"], ["a"]),  # shrinking catalog
        (["u1", "u1"], ["a", "b"]),  # same catalog
    ],
)
def test_refit_matches_fresh_model(header, replacement_users, replacement_items):
    first = _make_frame(header, ["u1", "u1"], ["a", "b"])
    replacement = _make_frame(header, replacement_users, replacement_items)

    model = SAR(**header)
    model.fit(first)
    model.fit(replacement)

    fresh = SAR(**header)
    fresh.fit(replacement)

    assert model.user2index == fresh.user2index
    assert model.item2index == fresh.item2index
    assert model.index2user == fresh.index2user
    assert model.index2item == fresh.index2item
    assert model.n_users == fresh.n_users
    assert model.n_items == fresh.n_items
    assert model.user_affinity.shape == fresh.user_affinity.shape
    np.testing.assert_array_equal(
        model.user_affinity.toarray(), fresh.user_affinity.toarray()
    )
    np.testing.assert_array_equal(
        np.asarray(model.item_similarity), np.asarray(fresh.item_similarity)
    )


def test_set_index_is_kept_across_fits(header):
    # an index explicitly set by the user (e.g. covering train and test data)
    # must not be overwritten by `fit`
    catalog = _make_frame(header, ["u1", "u1", "u2"], ["a", "b", "c"])
    train = _make_frame(header, ["u1", "u1"], ["a", "b"])

    model = SAR(**header)
    model.set_index(catalog)
    model.fit(train)
    model.fit(train)

    assert model.n_users == 2
    assert model.n_items == 3
    assert model.user_affinity.shape == (2, 3)


@pytest.mark.parametrize("explicit_index", [False, True])
def test_refit_resets_user_frequencies(header, explicit_index):
    first = _make_frame(header, ["u1", "u2", "u3"], ["a", "a", "a"])
    replacement = _make_frame(header, ["u1", "u1"], ["a", "b"])

    def new_model():
        model = SAR(**header)
        if explicit_index:
            model.set_index(pd.concat([first, replacement]))
        return model

    model = new_model()
    model.fit(first)
    model.get_popularity_based_topk(top_k=1, items=False)
    model.fit(replacement)

    fresh = new_model()
    fresh.fit(replacement)

    assert_frame_equal(
        model.get_popularity_based_topk(top_k=3, items=False),
        fresh.get_popularity_based_topk(top_k=3, items=False),
    )


def _make_timed_frame(header, user, items, timestamp):
    frame = _make_frame(header, [user] * len(items), items)
    frame[header["col_timestamp"]] = timestamp
    return frame


@pytest.mark.parametrize("time_now", [None, 500 * 86400])
@pytest.mark.parametrize("second_timestamp", [10 * 86400, 2000 * 86400])
def test_refit_time_decay_matches_fresh_model(header, time_now, second_timestamp):
    # the reference time for time decay must come from the constructor argument
    # (or the data being fitted), not from a previous call to `fit`
    first = _make_timed_frame(header, "u1", ["a", "b"], 1000 * 86400)
    replacement = _make_timed_frame(header, "u2", ["c", "d"], second_timestamp)

    model = SAR(timedecay_formula=True, time_now=time_now, **header)
    model.fit(first)
    model.fit(replacement)

    fresh = SAR(timedecay_formula=True, time_now=time_now, **header)
    fresh.fit(replacement)

    assert model.time_now == fresh.time_now
    np.testing.assert_allclose(
        model.user_affinity.toarray(), fresh.user_affinity.toarray()
    )


@pytest.fixture(
    params=[
        {},
        {
            "col_user": "person",
            "col_item": "product",
            "col_rating": "weight",
            "col_prediction": "score",
        },
    ],
    ids=["default_columns", "custom_columns"],
)
def fitted_sar_remove_seen(request):
    model = SAR(**request.param)
    train = pd.DataFrame(
        {
            model.col_user: [
                "first",
                "second",
                "second",
                "complete",
                "complete",
                "complete",
                "complete",
            ],
            model.col_item: [41, 41, 7, 41, 7, 93, 18],
            model.col_rating: [2.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    model.fit(train)
    return model


def test_score_remove_seen_respects_requested_user_order(fitted_sar_remove_seen):
    model = fitted_sar_remove_seen
    users = pd.DataFrame({model.col_user: ["second", "first", "second"]})
    unmasked = model.score(users)

    masked = np.asarray(model.score(users, remove_seen=True))

    expected_mask = np.zeros_like(unmasked, dtype=bool)
    expected_mask[0, [model.item2index[41], model.item2index[7]]] = True
    expected_mask[1, model.item2index[41]] = True
    assert masked.shape == (2, 4)
    np.testing.assert_array_equal(np.isneginf(masked), expected_mask)
    np.testing.assert_array_equal(masked[~expected_mask], unmasked[~expected_mask])


def test_score_remove_seen_does_not_change_later_scores(fitted_sar_remove_seen):
    model = fitted_sar_remove_seen
    users = pd.DataFrame({model.col_user: ["second", "first"]})
    before = model.score(users)
    affinity = model.user_affinity.copy()
    similarity = model.item_similarity.copy()

    first_masked = model.score(users, remove_seen=True)
    second_masked = model.score(users, remove_seen=True)

    np.testing.assert_array_equal(first_masked, second_masked)
    np.testing.assert_array_equal(model.score(users), before)
    assert (model.user_affinity != affinity).nnz == 0
    np.testing.assert_array_equal(model.item_similarity, similarity)


@pytest.mark.parametrize("top_k", [1, 3, 10])
@pytest.mark.parametrize("sort_top_k", [False, True])
def test_recommend_remove_seen_returns_only_available_candidates(
    fitted_sar_remove_seen, top_k, sort_top_k
):
    model = fitted_sar_remove_seen
    users = pd.DataFrame({model.col_user: ["second", "complete", "first", "second"]})
    unseen = {"first": {7, 93, 18}, "second": {93, 18}, "complete": set()}

    recommendations = model.recommend_k_items(
        users, top_k=top_k, sort_top_k=sort_top_k, remove_seen=True
    )

    assert np.isfinite(recommendations[model.col_prediction]).all()
    assert not recommendations.duplicated([model.col_user, model.col_item]).any()
    for user, candidates in unseen.items():
        rows = recommendations[recommendations[model.col_user] == user]
        assert len(rows) == min(top_k, len(candidates))
        assert set(rows[model.col_item]) <= candidates
        if top_k >= len(candidates):
            assert set(rows[model.col_item]) == candidates
        if sort_top_k:
            assert rows[model.col_prediction].is_monotonic_decreasing


@pytest.mark.parametrize("rating", [0.0, -1.0])
def test_recommend_remove_seen_with_non_positive_ratings(header, rating):
    # User 1 has seen items 1 and 2, and rated item 2 with zero or a negative value.
    train = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, rating),
            (2, 1, 1.0),
            (2, 2, 1.0),
            (2, 3, 1.0),
            (3, 1, 1.0),
            (3, 4, 1.0),
        ],
        columns=[header["col_user"], header["col_item"], header["col_rating"]],
    )
    model = SAR(**header)
    model.fit(train)
    users = pd.DataFrame({header["col_user"]: [1]})

    recommendations = model.recommend_k_items(users, top_k=2, remove_seen=True)

    assert set(recommendations[header["col_item"]]) == {3, 4}
    assert np.isfinite(recommendations[DEFAULT_PREDICTION_COL]).all()


def test_recommend_remove_seen_returns_empty_for_fully_seen_catalog(
    fitted_sar_remove_seen,
):
    model = fitted_sar_remove_seen
    users = pd.DataFrame({model.col_user: ["complete"]})

    recommendations = model.recommend_k_items(users, top_k=10, remove_seen=True)

    assert recommendations.empty
    assert list(recommendations.columns) == [
        model.col_user,
        model.col_item,
        model.col_prediction,
    ]


def test_remove_seen_is_opt_in(fitted_sar_remove_seen):
    model = fitted_sar_remove_seen
    users = pd.DataFrame({model.col_user: ["complete"]})
    original_users = users.copy(deep=True)

    default = model.recommend_k_items(users, top_k=10, sort_top_k=True)
    explicit = model.recommend_k_items(
        users, top_k=10, sort_top_k=True, remove_seen=False
    )

    pd.testing.assert_frame_equal(default, explicit)
    assert set(default[model.col_item]) == set(model.item2index)
    assert np.isfinite(default[model.col_prediction]).all()
    np.testing.assert_array_equal(
        model.score(users), model.score(users, remove_seen=False)
    )
    model.recommend_k_items(users, top_k=10, remove_seen=True)
    pd.testing.assert_frame_equal(users, original_users)


@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_get_normalized_scores_cooccurrence(header, dtype):
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 2, 2, 3, 3],
            header["col_item"]: [1, 2, 2, 3, 1, 2],
            header["col_rating"]: np.array([5, 1, 4, 2, 3, 3], dtype=dtype),
        }
    )
    model = SAR(similarity_type="cooccurrence", normalize=True, **header)
    model.fit(train)
    users = pd.DataFrame({header["col_user"]: [1, 2, 3]})

    ratings = np.array([[5, 1, 0], [0, 4, 2], [3, 3, 0]])
    cooccurrence = np.array([[2, 2, 0], [2, 3, 1], [0, 1, 1]])
    scores = ratings @ cooccurrence
    counts = (ratings > 0) @ cooccurrence
    # Lowest and highest scores of each user, if they gave the same rating to
    # all their items: the lowest rating (1) and the highest one (5)
    low = 1 * counts.min(axis=1, keepdims=True)
    high = 5 * counts.max(axis=1, keepdims=True)
    expected = 1 + (5 - 1) * (scores - low) / (high - low)
    np.testing.assert_allclose(model.score(users), expected)

    recommendations = model.recommend_k_items(users, top_k=1, remove_seen=True)
    assert recommendations[header["col_user"]].tolist() == [1, 2, 3]
    assert recommendations[header["col_item"]].tolist() == [3, 1, 3]

    test = pd.DataFrame({header["col_user"]: [1, 2], header["col_item"]: [3, 1]})
    np.testing.assert_allclose(
        model.predict(test)[model.col_prediction], [expected[0, 2], expected[1, 0]]
    )


def test_get_normalized_scores_repeated_interactions(header):
    # User 1 interacted with item 1 twice; with time decay, each event is decayed
    # separately, so the normalization weights must be decayed per event too.
    day = 24 * 60 * 60
    time_now = 1_700_000_000
    train = pd.DataFrame(
        {
            header["col_user"]: [1, 1, 1, 2, 2, 3, 3],
            header["col_item"]: [1, 1, 2, 1, 3, 2, 3],
            header["col_rating"]: [5.0, 3.0, 4.0, 2.0, 5.0, 1.0, 4.0],
            header["col_timestamp"]: [
                time_now - 60 * day,
                time_now - 30 * day,
                time_now,
                time_now - 10 * day,
                time_now - 5 * day,
                time_now - 20 * day,
                time_now,
            ],
        }
    )

    model = SAR(**header, timedecay_formula=True, normalize=True)
    model.fit(train)

    decay = 0.5 ** ((time_now - train[header["col_timestamp"]]) / (30 * day))
    expected_affinity = (
        train.assign(decay=decay)
        .groupby([header["col_user"], header["col_item"]])["decay"]
        .sum()
    )
    unity_user_affinity = model.unity_user_affinity.toarray()
    for (user, item), value in expected_affinity.items():
        assert np.isclose(
            unity_user_affinity[model.user2index[user], model.item2index[item]],
            value,
        )

    # The affinity-weighted similarity sums of the unit weights are the bounds used to
    # rescale the scores, so the normalized scores change with them.
    actual = model.score(train)
    expected = np.array(
        [
            [3.36258872, 3.97541923, 2.01436159],
            [2.79903276, 1.95464504, 4.32412797],
            [1.53998657, 1.85819732, 3.56049888],
        ]
    )
    assert np.allclose(expected, actual)


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16"])
def test_fit_with_small_rating_dtype(header, dtype):
    # 40,000 users rate item 1, more than any of these dtypes can count
    n_users = 40_000
    train = pd.DataFrame(
        {
            header["col_user"]: np.append(np.arange(n_users), 0),
            header["col_item"]: np.append(np.ones(n_users, dtype=int), 2),
            header["col_rating"]: np.ones(n_users + 1, dtype=dtype),
        }
    )
    model = SAR(similarity_type="jaccard", **header)
    model.fit(train)

    assert model.item_frequencies.tolist() == [n_users, 1]
    assert model.item_similarity[0, 1] == pytest.approx(1 / n_users)
