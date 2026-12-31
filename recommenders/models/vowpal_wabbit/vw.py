# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""
Wrapper around the Vowpal Wabbit python bindings with the fit, predict and recommend_k_items
interface used by the other models in this repository. The model parameters are the vw command
line options, passed as keyword arguments, so `VW(q="ui", b=26)` is the same as `vw -q ui -b 26`.
The training parameters (epochs, learning rate and L2 regularization) are arguments of fit().
"""

import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import vowpalwabbit

from recommenders.evaluation.python_evaluation import get_top_k_items
from recommenders.utils.constants import (
    DEFAULT_USER_COL,
    DEFAULT_ITEM_COL,
    DEFAULT_RATING_COL,
    DEFAULT_TIMESTAMP_COL,
    DEFAULT_PREDICTION_COL,
)


def to_vw_file(df, output, col_user, col_item, label):
    """Write a DataFrame to a file in vw input format

    The bindings can also learn and predict from example strings held in memory, but
    going through a file is about twice as fast, because vw parses the whole file in
    native code instead of crossing the python boundary once per example.

    Args:
        df (pandas.DataFrame): input DataFrame
        output (str): path of the output file
        col_user (str): user column name
        col_item (str): item column name
        label (pandas.Series): label of every row, use empty strings for prediction
    """

    # convert each row to VW input format (https://github.com/VowpalWabbit/vowpal_wabbit/wiki/Input-format)
    # [label] [tag]|[user namespace] [user id feature] |[item namespace] [movie id feature]
    # label is the true rating, tag is the row position just used to link predictions to truth
    # user and item namespaces separate features to support interaction features through command line options
    lines = (
        label
        + " "
        + pd.Series(np.arange(len(df)), index=df.index).astype(str)
        + "|user "
        + df[col_user].astype(str)
        + " |item "
        + df[col_item].astype(str)
    )
    with open(output, "w") as f:
        f.write("\n".join(lines))
        f.write("\n")


def score(df, col_user, col_item, col_prediction, params, data_file, prediction_file):
    """Score a DataFrame with a trained model, used by every process when predicting in parallel

    Args:
        df (pandas.DataFrame): rows to score
        col_user (str): user column name
        col_item (str): item column name
        col_prediction (str): prediction column name
        params (str): vw prediction parameters pointing at data_file and prediction_file
        data_file (str): path of the vw input file to write
        prediction_file (str): path of the prediction file vw writes

    Returns:
        numpy.ndarray: predictions in the order of the rows of df
    """

    to_vw_file(df, data_file, col_user, col_item, pd.Series("", index=df.index))
    vowpalwabbit.Workspace(params).finish()
    predictions = pd.read_csv(
        prediction_file, sep=r"\s+", names=[col_prediction], index_col=1
    )[col_prediction]
    return predictions.reindex(range(len(df))).to_numpy()


class VW:
    """Vowpal Wabbit Class"""

    def __init__(
        self,
        col_user=DEFAULT_USER_COL,
        col_item=DEFAULT_ITEM_COL,
        col_rating=DEFAULT_RATING_COL,
        col_timestamp=DEFAULT_TIMESTAMP_COL,
        col_prediction=DEFAULT_PREDICTION_COL,
        binary_threshold=None,
        n_jobs=1,
        **kwargs,
    ):
        """Initialize model parameters

        Args:
            col_user (str): user column name
            col_item (str): item column name
            col_rating (str): rating column name
            col_timestamp (str): timestamp column name
            col_prediction (str): prediction column name
            binary_threshold (int): rating from which a training example is positive, only
                used with loss_function="logistic" without oaa
            n_jobs (int): number of processes used to predict, the rows are split in chunks
                that are scored in parallel
            kwargs: vw command line options, use True for options that are flags. The
                training parameters (epochs, learning rate and L2 regularization) are
                arguments of fit() instead
        """

        # create temporary files
        self.tempdir = TemporaryDirectory()
        self.train_file = os.path.join(self.tempdir.name, "train.dat")
        self.test_file = os.path.join(self.tempdir.name, "test.dat")
        self.model_file = os.path.join(self.tempdir.name, "vw.model")
        self.prediction_file = os.path.join(self.tempdir.name, "prediction.dat")

        # set DataFrame columns
        self.col_user = col_user
        self.col_item = col_item
        self.col_rating = col_rating
        self.col_timestamp = col_timestamp
        self.col_prediction = col_prediction

        self.binary_threshold = binary_threshold
        self.n_jobs = n_jobs
        # binary labels for logistic regression, multiclass (oaa) keeps the rating labels
        self.logistic = (
            kwargs.get("loss_function") == "logistic" and "oaa" not in kwargs
        )
        if self.logistic and binary_threshold is None:
            raise ValueError(
                "loss_function='logistic' needs binary_threshold, the rating from "
                "which a training example is positive"
            )
        self.train_params = self.parse_train_params(params=kwargs)
        self.test_params = self.parse_test_params(params=kwargs)

        # user item pairs and items seen during training, used by recommend_k_items
        self.seen = None
        self.items = None

    @staticmethod
    def to_vw_params(params):
        """Convert dictionary of parameters to a vw command line string.

        Args:
            params (dict): key = parameter, value = value (use True if parameter is just a flag)

        Returns:
            str: vw command line parameters
        """

        parts = []
        for k, v in params.items():
            if v is False:
                # don't add parameters with a value == False
                continue

            # add the correct hyphen to the parameter
            parts.append(f"-{k}" if len(k) == 1 else f"--{k}")
            if v is not True:
                # don't add an argument for parameters with value == True
                parts.append("{}".format(v))

        return " ".join(parts)

    def parse_train_params(self, params):
        """Parse input hyper-parameters to build vw train parameters

        Args:
            params (dict): key = parameter, value = value (use True if parameter is just a flag)

        Returns:
            str: vw command line parameters
        """

        # make a copy of the original hyper parameters
        train_params = params.copy()

        # remove options that are handled internally, not supported, test only parameters,
        # and the training parameters that are arguments of fit()
        invalid = [
            "data",
            "final_regressor",
            "invert_hash",
            "readable_model",
            "t",
            "testonly",
            "i",
            "initial_regressor",
            "link",
            "passes",
            "c",
            "cache",
            "l",
            "learning_rate",
            "l2",
        ]

        for option in invalid:
            if option in train_params:
                del train_params[option]

        train_params.update(
            {
                "d": self.train_file,
                "f": self.model_file,
                "quiet": params.get("quiet", True),
            }
        )
        return self.to_vw_params(params=train_params)

    def parse_test_params(self, params):
        """Parse input hyper-parameters to build vw test parameters

        Args:
            params (dict): key = parameter, value = value (use True if parameter is just a flag)

        Returns:
            str: vw command line parameters
        """

        # make a copy of the original hyper parameters
        test_params = params.copy()

        # remove options that are handled internally, not supported or train only parameters
        invalid = [
            "data",
            "f",
            "final_regressor",
            "initial_regressor",
            "test_only",
            "invert_hash",
            "readable_model",
            "b",
            "bit_precision",
            "holdout_off",
            "passes",
            "c",
            "cache",
            "k",
            "kill_cache",
            "l",
            "learning_rate",
            "l1",
            "l2",
            "initial_t",
            "power_t",
            "decay_learning_rate",
            "q",
            "quadratic",
            "cubic",
            "i",
            "interactions",
            "rank",
            "lrq",
            "lrqdropout",
            "oaa",
        ]
        for option in invalid:
            if option in test_params:
                del test_params[option]

        test_params.update(
            {
                "d": self.test_file,
                "i": self.model_file,
                "quiet": params.get("quiet", True),
                "p": self.prediction_file,
                "t": True,
            }
        )
        return self.to_vw_params(params=test_params)

    def to_vw_file(self, df, train=True):
        """Convert Pandas DataFrame to vw input format file

        Args:
            df (pandas.DataFrame): input DataFrame
            train (bool): flag for train mode (or test mode if False)
        """

        if train:
            if self.logistic:
                # vw's logistic loss needs labels in {-1, 1}, a 0 label has no gradient
                rating = pd.Series(
                    np.where(df[self.col_rating] >= self.binary_threshold, 1, -1),
                    index=df.index,
                )
            else:
                # we need to reset the rating type to an integer to simplify the vw formatting
                rating = df[self.col_rating].astype("int64")

            to_vw_file(
                df, self.train_file, self.col_user, self.col_item, rating.astype(str)
            )
        else:
            to_vw_file(
                df,
                self.test_file,
                self.col_user,
                self.col_item,
                pd.Series("", index=df.index),
            )

    def fit(self, df, epochs=1, learning_rate=0.5, l2=0.0):
        """Train model

        Args:
            df (pandas.DataFrame): input training data
            epochs (int): number of passes over the training data
            learning_rate (float): learning rate
            l2 (float): L2 regularization
        """

        # write dataframe to disk in vw format
        self.to_vw_file(df=df)

        # train model, multiple passes over the data need a cache file
        params = f"{self.train_params} --passes {epochs} -l {learning_rate} --l2 {l2}"
        if epochs > 1:
            params += " -c"
        # creating the workspace runs vw over the data file, finish() writes the model
        vowpalwabbit.Workspace(params).finish()

        # keep what was seen during training to build recommendations
        self.seen = df[[self.col_user, self.col_item]].drop_duplicates()
        self.items = self.seen[[self.col_item]].drop_duplicates()

    def save(self, path):
        """Save the trained model so it outlives this object

        The model is written to a temporary directory that is removed with the object,
        so serving a model trained here needs it copied out first.

        Args:
            path (str): path of the model file to write
        """

        shutil.copyfile(self.model_file, path)

    def load(self, path):
        """Load a model written by save()

        vw stores the options it was trained with in the model file, so the loaded model
        predicts with its own interactions, rank or oaa settings whatever this object was
        built with. Only predict() is available, recommend_k_items() needs fit() because
        it scores the items seen during training.

        Args:
            path (str): path of the model file to read
        """

        shutil.copyfile(path, self.model_file)

    def predict(self, df):
        """Predict results

        Args:
            df (pandas.DataFrame): input test data

        Returns:
            pandas.DataFrame: input data with the prediction column added
        """

        if self.n_jobs == 1:
            predictions = score(
                df,
                self.col_user,
                self.col_item,
                self.col_prediction,
                self.test_params,
                self.test_file,
                self.prediction_file,
            )
            return df.assign(**{self.col_prediction: predictions})

        # every process writes and scores its own chunk with its own copy of the files
        jobs = []
        bounds = np.linspace(0, len(df), self.n_jobs + 1, dtype=int)
        for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            chunk = df.iloc[start:end]
            data_file = os.path.join(self.tempdir.name, f"test_{i}.dat")
            prediction_file = os.path.join(self.tempdir.name, f"prediction_{i}.dat")
            params = self.test_params.replace(self.test_file, data_file).replace(
                self.prediction_file, prediction_file
            )
            jobs.append(
                (
                    chunk,
                    self.col_user,
                    self.col_item,
                    self.col_prediction,
                    params,
                    data_file,
                    prediction_file,
                )
            )

        with ProcessPoolExecutor(max_workers=self.n_jobs) as pool:
            predictions = list(pool.map(score, *zip(*jobs)))

        return df.assign(**{self.col_prediction: np.concatenate(predictions)})

    def recommend_k_items(self, test, top_k=10, remove_seen=False):
        """Recommend top K items for all users which are in the test set

        Every user in the test set is scored against every item seen during training.

        Args:
            test (pandas.DataFrame): users to test
            top_k (int): number of top items to recommend
            remove_seen (bool): flag to remove items seen in training from recommendation

        Returns:
            pandas.DataFrame: top k recommendation items for each user
        """

        users = test[[self.col_user]].drop_duplicates()
        candidates = pd.merge(users, self.items, how="cross")

        if remove_seen:
            candidates = pd.merge(
                candidates,
                self.seen,
                on=[self.col_user, self.col_item],
                how="left",
                indicator=True,
            )
            candidates = candidates[candidates["_merge"] == "left_only"].drop(
                columns="_merge"
            )

        scored = self.predict(candidates.reset_index(drop=True))
        top_items = get_top_k_items(
            scored, col_user=self.col_user, col_rating=self.col_prediction, k=top_k
        )
        return top_items[[self.col_user, self.col_item, self.col_prediction]]

    def __del__(self):
        self.tempdir.cleanup()
