"""The antibody panel model on simulated cells (panel_model.py also runs on the website)."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from immunopheno import panel_model

CELLS_PER_TYPE = 200
LOW, HIGH = 2, 12            # simulated values; the model treats values below its shift (8) as not detected


@pytest.fixture
def cells() -> dict:
    """Simulated cells in the format of load_panel_cells(): antibody AB_i is high on cell type i only."""
    generator = np.random.default_rng(0)
    cell_type = np.repeat([0, 1, 2], CELLS_PER_TYPE)                          # (600,)
    values = pd.DataFrame({
        f"AB_{i} (CD{i})": np.where(cell_type == i, HIGH, LOW) + generator.normal(0, 0.3, len(cell_type)) for i in range(3)})
    return {
        "values": values, "cell_type": cell_type, "experiment": np.arange(len(cell_type)) % 2,
        "weight": np.ones(len(cell_type)),
        "experiments": [["1", "BTO:1"], ["2", "BTO:2"]],
        "cell_types": [[f"CL:{i}", f"type {i}"] for i in range(3)],
        "antibodies": [[f"AB_{i}", f"CD{i}", f"clone {i}"] for i in range(3)],
        "families": {**{f"CL:{i}": [f"type {i}", [i]] for i in range(3)}, "CL:parent": ["parent type", [0, 1]]},
    }


def test_panel_separates_the_types(cells):
    panel = panel_model.design_panel(cells, ["CL:0"], ["CL:1"], [], panel_size=1)
    (antibody,), gates = panel["antibodies"], {gate["class"]: gate for gate in panel["gates"]}
    assert antibody["ids"] in (["AB_0"], ["AB_1"]) and antibody["measured"] == 1
    assert all(gate["purity"] == gate["yield"] == 1 for gate in gates.values())

    # The gate of the target is on the correct side of the threshold
    (condition,) = gates["CL:0"]["conditions"]
    is_marker_of_target = antibody["ids"] == ["AB_0"]
    assert (condition["above"] is not None) == is_marker_of_target
    assert LOW < (condition["above"] or condition["upTo"]) < HIGH


def test_fewer_antibodies_if_fewer_are_enough(cells):
    panel = panel_model.design_panel(cells, ["CL:0"], panel_size=3)
    assert 1 <= len(panel["antibodies"]) <= 3
    assert np.shape(panel["levels"]) == (len(panel["antibodies"]), len(panel["classes"]))
    assert sum(antibody["importance"] for antibody in panel["antibodies"]) == pytest.approx(1)


def test_gating_steps_lead_to_the_cells_of_the_gate(cells):
    panel = panel_model.design_panel(cells, ["CL:0", "CL:1"], panel_size=3)
    for gate in panel["gates"]:
        in_gate = np.array(gate["passed"]) == len(gate["steps"])
        assert in_gate.sum() == gate["cells"]
        assert [condition for step in gate["steps"] for condition in step] == gate["conditions"]
        assert all(len(step) == 2 for step in gate["steps"][:-1])
        is_class = np.array(panel["cells"]["class"]) == [c["id"] for c in panel["classes"]].index(gate["class"])
        assert is_class[in_gate].mean() == pytest.approx(gate["purity"])


def test_parent_type_uses_its_subtypes(cells):
    reference = panel_model.sampled_reference(cells, ["CL:parent"], ["CL:2"])
    assert reference.groupby("idCL").size().to_dict() == {"CL:parent": 2 * CELLS_PER_TYPE, "CL:2": CELLS_PER_TYPE}


def test_empty_tissue_list_is_all_tissues(cells):
    everything = panel_model.sampled_reference(cells, ["CL:0"], (), None)
    pd.testing.assert_frame_equal(panel_model.sampled_reference(cells, ["CL:0"], [], []), everything)
    assert set(panel_model.sampled_reference(cells, ["CL:0"], [], ["BTO:1"])["idExperiment"]) == {0}


def test_messages(cells):
    with pytest.raises(ValueError, match="No background cells are left"):
        panel_model.sampled_reference(cells, ["CL:parent"], ["CL:0"])
    with pytest.raises(ValueError, match='"type 0" has no cells'):
        without_type_0 = {**cells, "cell_type": np.maximum(cells["cell_type"], 1)}
        panel_model.sampled_reference(without_type_0, ["CL:0", "CL:1"])


def test_imports_work_in_the_browser():
    """Only the standard library, numpy, pandas and scikit-learn: the website has nothing else."""
    tree = ast.parse(Path(panel_model.__file__).read_text())
    modules = {name.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names}
    modules |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert modules <= set(sys.stdlib_module_names) | {"numpy", "pandas", "sklearn"}
