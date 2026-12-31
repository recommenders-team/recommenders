# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


from unittest import mock

import numpy as np
import pandas as pd
import pytest

from recommenders.datasets.covid_utils import retrieve_text


@pytest.mark.parametrize(
    "pdf, pmc, expected",
    [
        ("pdf.json", "pmc.json", "pdf.json"),
        ("pdf.json", np.nan, "pdf.json"),
        ("", "pmc.json", "pmc.json"),
        (np.nan, "pmc.json", "pmc.json"),
        (None, "pmc.json", "pmc.json"),
    ],
)
def test_retrieve_text_falls_back_to_pmc(pdf, pmc, expected):
    entry = pd.Series({"pdf_json_files": pdf, "pmc_json_files": pmc})
    with mock.patch("recommenders.datasets.covid_utils.requests.get") as get:
        get.return_value.json.return_value = {
            "body_text": [{"text": "first"}, {"text": "second"}]
        }
        text = retrieve_text(entry, "container")

    assert text == "first second"
    assert get.call_args.args[0].endswith(f"/container/{expected}")
