# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import os
import zipfile

import pytest

from recommenders.datasets.mind import extract_mind


@pytest.mark.parametrize("relative", [True, False])
def test_extract_mind_next_to_the_zip(tmp_path, monkeypatch, relative):
    for name in ["train", "valid"]:
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as f:
            f.writestr("news.tsv", name)
    cwd = tmp_path if relative else tmp_path / "cwd"
    cwd.mkdir(exist_ok=True)
    monkeypatch.chdir(cwd)
    folder = "" if relative else str(tmp_path)

    train_path, valid_path = extract_mind(
        os.path.join(folder, "train.zip"), os.path.join(folder, "valid.zip")
    )

    assert train_path == os.path.join(folder, "train")
    assert valid_path == os.path.join(folder, "valid")
    assert (tmp_path / "train" / "news.tsv").read_text() == "train"
    assert (tmp_path / "valid" / "news.tsv").read_text() == "valid"
    assert relative or not list(cwd.iterdir())
