# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import os
import pickle
import numpy as np
import pytest

try:
    from recommenders.models.deeprec.deeprec_utils import (
        cal_metric,
        prepare_hparams,
        download_deeprec_resources,
        load_yaml,
        load_dict,
    )
except ImportError:
    pass  # skip this import if we are in cpu environment


@pytest.mark.parametrize(
    "must_exist_attributes", ["FEATURE_COUNT", "data_format", "dim"]
)
@pytest.mark.gpu
def test_prepare_hparams(deeprec_resource_path, must_exist_attributes):
    data_path = os.path.join(deeprec_resource_path, "xdeepfm")
    yaml_file = os.path.join(data_path, "xDeepFM.yaml")
    if not os.path.exists(yaml_file):
        download_deeprec_resources(
            "https://raw.githubusercontent.com/recommenders-team/resources/main/deeprec/",
            data_path,
            "xdeepfmresources.zip",
        )
    hparams = prepare_hparams(yaml_file)

    assert hasattr(hparams, must_exist_attributes) is True


@pytest.mark.gpu
def test_load_yaml_file(deeprec_resource_path):
    data_path = os.path.join(deeprec_resource_path, "xdeepfm")
    yaml_file = os.path.join(data_path, "xDeepFM.yaml")

    if not os.path.exists(yaml_file):
        download_deeprec_resources(
            "https://raw.githubusercontent.com/recommenders-team/resources/main/deeprec/",
            data_path,
            "xdeepfmresources.zip",
        )
    config = load_yaml(yaml_file)

    assert config is not None


class _Exploit:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_load_dict(tmp_path):
    vocab = {"default_mid": 0, "item1": 1, "item2": 2}
    vocab_file = tmp_path / "vocab.pkl"
    with open(vocab_file, "wb") as f:
        pickle.dump(vocab, f)
    assert load_dict(vocab_file) == vocab

    malicious_file = tmp_path / "malicious.pkl"
    with open(malicious_file, "wb") as f:
        pickle.dump(_Exploit(), f)
    with pytest.raises(pickle.UnpicklingError):
        load_dict(malicious_file)


def test_cal_metric_logloss_with_ragged_groups():
    labels = [
        np.array([1, 0, 0]),
        np.array([1, 0]),
        np.array([0, 1, 0, 1]),
    ]
    preds = [
        np.array([0.9, 0.1, 0.2]),
        np.array([0.8, 0.4]),
        np.array([0.3, 0.7, 0.05, 0.95]),
    ]

    result = cal_metric(
        labels,
        preds,
        ["logloss", "group_auc", "mean_mrr", "ndcg@5;10"],
    )

    assert result == {
        "logloss": 0.2204,
        "group_auc": 1.0,
        "mean_mrr": 0.9167,
        "ndcg@5": 1.0,
        "ndcg@10": 1.0,
    }


def test_cal_metric_logloss_with_flat_inputs():
    labels = [1, 0, 1, 0]
    preds = [1.0, 0.0, 0.7, 0.2]

    result = cal_metric(labels, preds, ["logloss", "auc", "acc", "f1"])

    assert result == {"logloss": 0.145, "auc": 1.0, "acc": 1.0, "f1": 1.0}


def test_cal_metric_hit_with_list_groups():
    labels = [[0, 1, 0], [1, 0]]
    preds = [[0.2, 0.9, 0.1], [0.3, 0.8]]
    metrics = ["hit@1;2"]

    result = cal_metric(labels, preds, metrics)

    assert result == {"hit@1": 0.5, "hit@2": 1.0}
    assert result == cal_metric([np.array(x) for x in labels], preds, metrics)
