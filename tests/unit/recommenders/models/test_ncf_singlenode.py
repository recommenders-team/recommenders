# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import os
import shutil
import pytest
import numpy as np
import pandas as pd

from recommenders.models.ncf.ncf_singlenode import NCF
from recommenders.models.ncf.dataset import Dataset
from recommenders.utils.constants import (
    DEFAULT_USER_COL,
    DEFAULT_ITEM_COL,
    SEED,
)


N_NEG = 5
N_NEG_TEST = 10


@pytest.mark.gpu
@pytest.mark.parametrize(
    "model_type, n_users, n_items", [("NeuMF", 1, 1), ("GMF", 10, 10), ("MLP", 4, 8)]
)
def test_init(model_type, n_users, n_items):
    model = NCF(
        n_users=n_users, n_items=n_items, model_type=model_type, n_epochs=1, seed=SEED
    )
    # model type
    assert model.model_type == model_type.lower()
    # number of users in dataset
    assert model.n_users == n_users
    # number of items in dataset
    assert model.n_items == n_items
    # dimension of gmf user embedding
    assert model.embedding_gmf_P.weight.shape == (n_users, model.n_factors)
    # dimension of gmf item embedding
    assert model.embedding_gmf_Q.weight.shape == (n_items, model.n_factors)
    # dimension of mlp user embedding
    assert model.embedding_mlp_P.weight.shape == (n_users, model.n_factors)
    # dimension of mlp item embedding
    assert model.embedding_mlp_Q.weight.shape == (n_items, model.n_factors)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "model_type, n_users, n_items", [("NeuMF", 5, 5), ("GMF", 5, 5), ("MLP", 5, 5)]
)
def test_regular_save_load(model_type, n_users, n_items):
    ckpt = ".%s" % model_type
    if os.path.exists(ckpt):
        shutil.rmtree(ckpt)

    model = NCF(
        n_users=n_users, n_items=n_items, model_type=model_type, n_epochs=1, seed=SEED
    )
    model.save(ckpt)
    if model.model_type == "neumf":
        P = model.embedding_gmf_P.weight.detach().cpu().numpy()
        Q = model.embedding_mlp_Q.weight.detach().cpu().numpy()
    elif model.model_type == "gmf":
        P = model.embedding_gmf_P.weight.detach().cpu().numpy()
        Q = model.embedding_gmf_Q.weight.detach().cpu().numpy()
    elif model.model_type == "mlp":
        P = model.embedding_mlp_P.weight.detach().cpu().numpy()
        Q = model.embedding_mlp_Q.weight.detach().cpu().numpy()

    del model
    model = NCF(
        n_users=n_users, n_items=n_items, model_type=model_type, n_epochs=1, seed=SEED
    )

    if model.model_type == "neumf":
        model.load(neumf_dir=ckpt)
        P_ = model.embedding_gmf_P.weight.detach().cpu().numpy()
        Q_ = model.embedding_mlp_Q.weight.detach().cpu().numpy()
    elif model.model_type == "gmf":
        model.load(gmf_dir=ckpt)
        P_ = model.embedding_gmf_P.weight.detach().cpu().numpy()
        Q_ = model.embedding_gmf_Q.weight.detach().cpu().numpy()
    elif model.model_type == "mlp":
        model.load(mlp_dir=ckpt)
        P_ = model.embedding_mlp_P.weight.detach().cpu().numpy()
        Q_ = model.embedding_mlp_Q.weight.detach().cpu().numpy()

    # test load function
    assert np.array_equal(P, P_)
    assert np.array_equal(Q, Q_)

    if os.path.exists(ckpt):
        shutil.rmtree(ckpt)


@pytest.mark.gpu
@pytest.mark.parametrize("n_users, n_items", [(5, 5), (4, 8)])
def test_neumf_save_load(n_users, n_items):
    model_type = "gmf"
    ckpt_gmf = ".%s" % model_type
    if os.path.exists(ckpt_gmf):
        shutil.rmtree(ckpt_gmf)
    model = NCF(n_users=n_users, n_items=n_items, model_type=model_type, n_epochs=1)
    model.save(ckpt_gmf)
    P_gmf = model.embedding_gmf_P.weight.detach().cpu().numpy()
    Q_gmf = model.embedding_gmf_Q.weight.detach().cpu().numpy()
    del model

    model_type = "mlp"
    ckpt_mlp = ".%s" % model_type
    if os.path.exists(ckpt_mlp):
        shutil.rmtree(ckpt_mlp)
    model = NCF(n_users=n_users, n_items=n_items, model_type=model_type, n_epochs=1)
    model.save(".%s" % model_type)
    P_mlp = model.embedding_mlp_P.weight.detach().cpu().numpy()
    Q_mlp = model.embedding_mlp_Q.weight.detach().cpu().numpy()
    del model

    model_type = "neumf"
    model = NCF(n_users=n_users, n_items=n_items, model_type=model_type, n_epochs=1)
    model.load(gmf_dir=ckpt_gmf, mlp_dir=ckpt_mlp)

    P_gmf_ = model.embedding_gmf_P.weight.detach().cpu().numpy()
    Q_gmf_ = model.embedding_gmf_Q.weight.detach().cpu().numpy()

    P_mlp_ = model.embedding_mlp_P.weight.detach().cpu().numpy()
    Q_mlp_ = model.embedding_mlp_Q.weight.detach().cpu().numpy()

    assert np.array_equal(P_gmf, P_gmf_)
    assert np.array_equal(Q_gmf, Q_gmf_)
    assert np.array_equal(P_mlp, P_mlp_)
    assert np.array_equal(Q_mlp, Q_mlp_)

    if os.path.exists(ckpt_gmf):
        shutil.rmtree(ckpt_gmf)
    if os.path.exists(ckpt_mlp):
        shutil.rmtree(ckpt_mlp)


@pytest.mark.gpu
@pytest.mark.parametrize("model_type", ["NeuMF", "GMF", "MLP"])
def test_fit(dataset_ncf_files_sorted, model_type):
    train_path, test_path, _ = dataset_ncf_files_sorted
    data = Dataset(
        train_file=train_path, test_file=test_path, n_neg=N_NEG, n_neg_test=N_NEG_TEST
    )
    model = NCF(
        n_users=data.n_users, n_items=data.n_items, model_type=model_type, n_epochs=1
    )
    model.fit(data)


@pytest.mark.gpu
@pytest.mark.parametrize("model_type", ["NeuMF", "GMF", "MLP"])
def test_predict(dataset_ncf_files_sorted, model_type):
    # test data format
    train_path, test_path, _ = dataset_ncf_files_sorted
    test = pd.read_csv(test_path)
    data = Dataset(
        train_file=train_path, test_file=test_path, n_neg=N_NEG, n_neg_test=N_NEG_TEST
    )
    model = NCF(
        n_users=data.n_users, n_items=data.n_items, model_type=model_type, n_epochs=1
    )
    model.fit(data)

    test_users, test_items = list(test[DEFAULT_USER_COL]), list(test[DEFAULT_ITEM_COL])

    assert type(model.predict(test_users[0], test_items[0])) == float

    res = model.predict(test_users, test_items, is_list=True)

    assert type(res) == list
    assert len(res) == len(test)


@pytest.mark.gpu
@pytest.mark.parametrize("model_type", ["NeuMF", "GMF", "MLP"])
def test_predict_after_load(dataset_ncf_files_sorted, model_type, tmp_path):
    train_path, test_path, _ = dataset_ncf_files_sorted
    test = pd.read_csv(test_path)
    data = Dataset(
        train_file=train_path, test_file=test_path, n_neg=N_NEG, n_neg_test=N_NEG_TEST
    )
    params = dict(
        n_users=data.n_users, n_items=data.n_items, model_type=model_type, n_epochs=1
    )
    model = NCF(**params)
    model.fit(data)
    model.save(str(tmp_path))

    loaded = NCF(**params)
    loaded.load(**{model_type.lower() + "_dir": str(tmp_path)})

    users, items = list(test[DEFAULT_USER_COL]), list(test[DEFAULT_ITEM_COL])
    assert loaded.predict(users, items, is_list=True) == model.predict(
        users, items, is_list=True
    )
