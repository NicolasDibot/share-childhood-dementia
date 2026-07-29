from __future__ import annotations

import numpy as np
import pandas as pd
from finance_clean_sensitivity import _add_clean_finance_inputs


def test_clean_four_item_financial_inputs_exclude_non_substantive_states() -> None:
    frame = pd.DataFrame(
        {
            "cc733_": [2, 1, 0, 1],
            "cc734__Yes": [1, 0, 0, 0],
            "cc734__No": [0, 1, 1, 1],
            "cc734__Missing": [0, 1, 0, 0],
            "cc735__Yes": [0, 1, 0, 1],
            "cc735__No": [1, 0, 1, 0],
            "cc736__1": [1, 0, 0, 0],
            "cc736__Missing": [0, 1, 0, 0],
            "cc736__Never lived with father/father was not alive (SPONTANEOUS ONLY)": [
                0,
                0,
                1,
                0,
            ],
            "cc736__Refusal": [0, 0, 0, 0],
            "cc736__Father never worked/always disabled (SPONTANEOUS ONLY)": [
                0,
                0,
                0,
                0,
            ],
        }
    )

    clean = _add_clean_finance_inputs(frame, include_cc736_yes=True)

    assert clean["finance_cc733"].tolist() == [2, 1, 0, 1]
    assert clean.loc[0, "finance_cc734_move"] == 1
    assert np.isnan(clean.loc[1, "finance_cc734_move"])
    assert clean.loc[0, "finance_cc736_father_no_job"] == 1
    assert np.isnan(clean.loc[1, "finance_cc736_father_no_job"])
    assert np.isnan(clean.loc[2, "finance_cc736_father_no_job"])
    assert clean.loc[3, "finance_cc736_father_no_job"] == 0


def test_three_item_specification_omits_father_employment() -> None:
    frame = pd.DataFrame(
        {
            "cc733_": [0, 1],
            "cc734__Yes": [0, 1],
            "cc734__No": [1, 0],
            "cc735__Yes": [0, 1],
            "cc735__No": [1, 0],
            "cc736__1": [0, 1],
        }
    )

    clean = _add_clean_finance_inputs(frame, include_cc736_yes=False)

    assert "finance_cc736_father_no_job" not in clean.columns
