# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import pandas as pd
import pytest

from recommenders.models.deeprec.DataModel.ImplicitCF import ImplicitCF


def _check_batches(data, batch_size, expected_users):
    """Check the sampled triples against the reindexed train set."""
    positives = data.train.groupby("userID")["itemID"].apply(set).to_dict()
    sampled_users = set()
    for _ in range(50):
        users, pos_items, neg_items = data.train_loader(batch_size)
        assert len(users) == len(pos_items) == len(neg_items) == batch_size
        for user, pos_item, neg_item in zip(users, pos_items, neg_items):
            assert pos_item in positives[user]
            assert neg_item not in positives[user]
        sampled_users.update(data.id2user[user] for user in users)
    assert sampled_users == expected_users


@pytest.mark.parametrize("batch_size", [2, 3, 4, 8])
def test_train_loader_with_users_without_positive_ratings(batch_size):
    # User 2 only has a rating of 0, which is not an interaction
    train = pd.DataFrame(
        {
            "userID": [1, 1, 2, 3, 3, 4, 4],
            "itemID": [1, 2, 3, 3, 4, 5, 6],
            "rating": [5, 4, 0, 5, 3, 4, 4],
        }
    )
    data = ImplicitCF(train=train, seed=42)
    _check_batches(data, batch_size, expected_users={1, 3, 4})


@pytest.mark.parametrize("batch_size", [2, 4, 8])
def test_train_loader_with_users_only_in_test(batch_size):
    train = pd.DataFrame(
        {"userID": [1, 1, 2, 2], "itemID": [1, 2, 3, 4], "rating": [5, 4, 3, 5]}
    )
    test = pd.DataFrame({"userID": [3, 4, 5], "itemID": [1, 2, 3], "rating": [4, 5, 3]})
    data = ImplicitCF(train=train, test=test, seed=42)
    _check_batches(data, batch_size, expected_users={1, 2})
