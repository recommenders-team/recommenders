# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

from pathlib import Path

import pandas as pd
import numpy as np
import pytest

from recommenders.datasets.sparse import AffinityMatrix
from recommenders.utils.constants import (
    DEFAULT_USER_COL,
    DEFAULT_ITEM_COL,
    DEFAULT_RATING_COL,
    DEFAULT_TIMESTAMP_COL,
)


@pytest.fixture(scope="module")
def test_specs():
    return {"number_of_items": 50, "number_of_users": 20, "seed": 123}


# generate a syntetic dataset
@pytest.fixture(scope="module")
def python_dataset(test_specs):

    """Get Python labels"""

    def random_date_generator(start_date, range_in_days):
        """Helper function to generate random timestamps.

        Reference: https://stackoverflow.com/questions/41006182/generate-random-dates-within-a-range-in-numpy
        """

        days_to_add = np.arange(0, range_in_days)
        random_dates = []

        for i in range(range_in_days):
            random_date = np.datetime64(start_date) + np.random.choice(days_to_add)
            random_dates.append(random_date)

        return random_dates

    # fix the the random seed
    np.random.seed(test_specs["seed"])

    # generates the user/item affinity matrix. Ratings are from 1 to 5, with 0s denoting unrated items
    X = np.random.randint(
        low=0,
        high=6,
        size=(test_specs["number_of_users"], test_specs["number_of_items"]),
    )

    # In the main code, input data are passed as pandas dataframe. Below we generate such df from the above matrix
    userids = []

    for i in range(1, test_specs["number_of_users"] + 1):
        userids.extend([i] * test_specs["number_of_items"])

    itemids = [i for i in range(1, test_specs["number_of_items"] + 1)] * test_specs[
        "number_of_users"
    ]
    ratings = np.reshape(X, -1)

    # create dataframe
    results = pd.DataFrame.from_dict(
        {
            DEFAULT_USER_COL: userids,
            DEFAULT_ITEM_COL: itemids,
            DEFAULT_RATING_COL: ratings,
            DEFAULT_TIMESTAMP_COL: random_date_generator(
                "2018-01-01",
                test_specs["number_of_users"] * test_specs["number_of_items"],
            ),
        }
    )

    # here we eliminate the missing ratings to obtain a standard form of the df as that of real data.
    results = results[results.rating != 0]

    return results


def test_df_to_sparse(python_dataset):
    # initialize the splitter
    header = {
        "col_user": DEFAULT_USER_COL,
        "col_item": DEFAULT_ITEM_COL,
        "col_rating": DEFAULT_RATING_COL,
    }

    # instantiate the affinity matrix
    am = AffinityMatrix(df=python_dataset, **header)

    # obtain the sparse matrix representation of the input dataframe
    X, _, _ = am.gen_affinity_matrix()

    # check that the generated matrix has the correct dimensions
    assert (X.shape[0] == python_dataset.userID.unique().shape[0]) & (
        X.shape[1] == python_dataset.itemID.unique().shape[0]
    )


def test_sparse_to_df(python_dataset):
    # initialize the splitter
    header = {
        "col_user": DEFAULT_USER_COL,
        "col_item": DEFAULT_ITEM_COL,
        "col_rating": DEFAULT_RATING_COL,
    }

    # instantiate the the affinity matrix
    am = AffinityMatrix(df=python_dataset, **header)

    # generate the sparse matrix representation
    X, _, _ = am.gen_affinity_matrix()

    # use the inverse function to generate a pandas df from a sparse matrix ordered by userID
    df = am.map_back_sparse(X, kind="ratings")

    # tests: check that the two dataframes have the same elements in the same positions.
    assert (
        df.userID.values.all()
        == python_dataset.sort_values(by=["userID"]).userID.values.all()
    )

    assert (
        df.itemID.values.all()
        == python_dataset.sort_values(by=["userID"]).itemID.values.all()
    )

    assert (
        df.rating.values.all()
        == python_dataset.sort_values(by=["userID"]).rating.values.all()
    )


def make_matrix(**options):
    df = pd.DataFrame(
        {DEFAULT_USER_COL: [7], DEFAULT_ITEM_COL: [19], DEFAULT_RATING_COL: [4]}
    )
    return AffinityMatrix(df, **options)


def test_affinity_matrix_no_ratings():
    am = make_matrix(items_list=[19, 22])
    am.df = am.df.iloc[:0]
    X, users, items = am.gen_affinity_matrix()
    assert X.shape == (0, 2)
    assert users == {}
    assert items == {19: 0, 22: 1}


@pytest.mark.parametrize(
    "items_list, message", [([19, 19], "unique"), ([1, 2], "items_list")]
)
def test_affinity_matrix_invalid_items_list(items_list, message):
    with pytest.raises(ValueError, match=message):
        make_matrix(items_list=items_list).gen_affinity_matrix()


def test_map_back_sparse_wrong_shape():
    am = make_matrix()
    am.gen_affinity_matrix()
    with pytest.raises(ValueError, match="shape"):
        am.map_back_sparse(np.ones((1, 2)), "ratings")


def test_affinity_matrix_save_path_object(tmp_path: Path):
    make_matrix(save_path=tmp_path).gen_affinity_matrix()
    assert (tmp_path / "user_dict.npy").is_file()
