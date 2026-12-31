"""The search model against statsmodels, on simulated cells (search_model.py also runs on the website)."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from immunopheno import search_model


@pytest.fixture
def cells() -> pd.DataFrame:
    """Simulated cells of one antibody, (n_cells, 3): experiment, cell_type (0 or 1), value."""
    generator = np.random.default_rng(0)
    parts = []
    for experiment in range(6):
        cell_type = generator.integers(0, 2, 200)
        value = 2 + 0.5 * (cell_type == 0) + generator.normal(0, 0.7) + generator.normal(0, 1, 200)
        parts.append(pd.DataFrame({"experiment": experiment, "cell_type": cell_type, "value": value}))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def data(cells) -> dict:
    """The same cells as totals, in the format of load_model_data()."""
    totals = cells.groupby(["experiment", "cell_type"])["value"].agg(["size", "sum", lambda v: (v ** 2).sum()])
    n_groups = len(totals)
    return {
        "experiments": [[str(e), "BTO:1"] for e in range(6)],
        "cell_types": [["CL:0", "target type"], ["CL:1", "other type"]],
        "antibodies": [["AB_1", "CD1"]],
        "descendants": [[], []],
        "antibody": np.zeros(n_groups, dtype=int),
        "experiment": totals.index.get_level_values(0).to_numpy(),
        "cell_type": totals.index.get_level_values(1).to_numpy(),
        "n": totals.iloc[:, 0].to_numpy(), "sum": totals.iloc[:, 1].to_numpy(), "sum_sq": totals.iloc[:, 2].to_numpy(),
        "n_background": np.zeros(n_groups, dtype=int),
    }


def test_same_as_statsmodels(cells, data):
    expected = smf.mixedlm("value ~ is_target", cells.assign(is_target=(cells["cell_type"] == 0).astype(int)),
                           groups=cells["experiment"]).fit(gtol=1e-8)
    for row in (search_model.find_antibodies(data, ["CL:0"], ["BTO:1"])[0],
                search_model.find_antibodies(data, ["CL:0"], ["BTO:1"], ["CL:1"])[0],
                search_model.find_cell_types(data, "AB_1", ["BTO:1"])[0]):
        assert row["coeff"] == pytest.approx(expected.params["is_target"], abs=1e-3)
        assert row["stderr"] == pytest.approx(expected.bse["is_target"], abs=1e-3)
        assert np.log10(row["p_val"]) == pytest.approx(np.log10(expected.pvalues["is_target"]), rel=1e-2)


def test_background_inside_target(data):
    with pytest.raises(ValueError, match="part of your target"):
        search_model.find_antibodies(data, ["CL:0"], ["BTO:1"], ["CL:0"])


def test_filters_choose_what_is_tested_not_the_cells(data):
    everything = search_model.find_antibodies(data, ["CL:0"])
    assert search_model.find_antibodies(data, ["CL:0"], ["BTO:1"], experiment_ids=[2]) == everything
    assert search_model.find_antibodies(data, ["CL:0"], ["BTO:other"]) == []
    assert search_model.find_antibodies(data, ["CL:0"], experiment_ids=[99]) == []
    assert search_model.find_cell_types(data, "AB_1", experiment_ids=[99]) == []


def test_group_without_own_cells(data):
    search_model.add_cell_type_group(data, "CL:parent", ["CL:0", "CL:without_cells"])
    parent, child = (search_model.find_antibodies(data, [cl_id])[0] for cl_id in ("CL:parent", "CL:0"))
    assert (parent["coeff"], parent["p_val"]) == (child["coeff"], child["p_val"])


def test_parents_of_the_data_file(data):
    """A parent type of the file works as target and as background, and has its name in the message."""
    parents = [["CL:parent", "parent type", [0]], ["CL:other_parent", "other parent", [1]]]
    file = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in data.items()}
    loaded = search_model.load_model_data(json.dumps({**file, "parents": parents}).encode())
    parent, child = (search_model.find_antibodies(loaded, [target], None, [background])[0]
                     for target, background in (("CL:parent", "CL:other_parent"), ("CL:0", "CL:1")))
    assert (parent["coeff"], parent["p_val"]) == (child["coeff"], child["p_val"])
    with pytest.raises(ValueError, match='"parent type" is part of your target'):
        search_model.find_antibodies(loaded, ["CL:0"], None, ["CL:parent"])


def test_unknown_ids_give_no_rows(data):
    assert search_model.find_antibodies(data, ["CL:9"], ["BTO:1"]) == []
    assert search_model.find_cell_types(data, "AB_9", ["BTO:1"]) == []


def test_imports_work_in_the_browser():
    """Only numpy and the standard library: the website has nothing else."""
    tree = ast.parse(Path(search_model.__file__).read_text())
    modules = {name.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names}
    modules |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert modules <= set(sys.stdlib_module_names) | {"numpy"}
