"""Cell annotation on simulated cells (cell_annotation.py also runs on the website)."""
import ast
import gzip
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from immunopheno import cell_annotation

TARGETS = ["CD3", "CD4", "CD8", "CD19", "CD14", "CD16", "CD56", "CD20"]
MARKERS = [["CD3", "CD4"], ["CD3", "CD8"], ["CD19", "CD20"], ["CD14"], ["CD16", "CD56"]]        # of each cell type
CELLS_PER_TYPE = 150
SOURCE_FILES = ["cell_annotation", "panel_model", "models", "data_processing", "hpca_genes_data", "irlb", "stvea_annotation",
                "stvea_class", "stvea_cluster", "stvea_controller", "stvea_data_processor", "stvea_mapping"]
IN_BROWSER = {"numpy", "pandas", "scipy", "sklearn", "statsmodels", "joblib"}


def _is_marker(cell_type: np.ndarray) -> np.ndarray:
    """(n_cells,) positions in MARKERS -> (n_cells, n_targets) bool"""
    return np.array([[target in markers for target in TARGETS] for markers in MARKERS])[cell_type]


@pytest.fixture
def cells() -> dict:
    """Simulated database cells in the format of panel_model.load_panel_cells(): two experiments, five cell types."""
    generator = np.random.default_rng(0)
    cell_type = np.repeat(np.arange(len(MARKERS)), CELLS_PER_TYPE)
    is_marker = _is_marker(cell_type)
    values = np.where(is_marker, generator.normal(10, 1, is_marker.shape), 0)
    antibodies = [[f"AB_{100000 + i}", target, f"clone {i}"] for i, target in enumerate(TARGETS)]
    return {
        "values": pd.DataFrame(values, columns=[f"{id_antibody} ({target})" for id_antibody, target, _ in antibodies]),
        "cell_type": cell_type, "experiment": np.arange(len(cell_type)) % 2, "weight": np.ones(len(cell_type)),
        "experiments": [["1", "BTO:1"], ["2", "BTO:2"]],
        "cell_types": [[f"CL:{i}", f"type {i}"] for i in range(len(MARKERS))], "antibodies": antibodies, "families": {}}


@pytest.fixture
def query() -> tuple:
    """Simulated raw counts, (750, 8), and the type of every cell, (750,)."""
    generator = np.random.default_rng(1)
    cell_type = generator.permutation(np.repeat(np.arange(len(MARKERS)), CELLS_PER_TYPE))
    mean = np.where(_is_marker(cell_type), 300, 8)
    counts = generator.negative_binomial(8, 8 / (8 + mean))
    return pd.DataFrame(counts, index=[f"cell-{i}" for i in range(len(counts))], columns=TARGETS), cell_type


def _choice(matches: list) -> dict:
    return {position: match["key"] for position, match in enumerate(matches) if match["key"]}


def test_cells_get_their_type(cells, query):
    counts, cell_type = query
    content, steps = counts.to_csv().encode(), []
    _, matches = cell_annotation.read_counts(content, cells)
    result = cell_annotation.annotate_cells(cells, content, _choice(matches), report=lambda *step: steps.append(step))
    found = np.array([type_["id"] for type_ in result["types"]] + [None])[result["cells"]["type"]]
    is_labelled = found != None                                                   # noqa: E711  (an array)
    assert result["cells"]["name"] == list(counts.index) and is_labelled.mean() > 0.9
    assert (found[is_labelled] == np.array([f"CL:{i}" for i in cell_type])[is_labelled]).mean() > 0.95
    assert sum(type_["cells"] for type_ in result["types"]) == is_labelled.sum()
    assert np.shape(result["positive"]) == (len(result["targets"]), len(result["types"]))
    assert steps[-1][0] == "transfer" and steps[-1][1] == steps[-1][2]


def test_file_formats(cells, query):
    counts = query[0]
    expected = [target.lower() for target in TARGETS]
    for content in (counts.to_csv(), counts.to_csv(sep="\t"), counts.T.to_csv(), counts.to_csv(index=False)):
        for compressed in (content.encode(), gzip.compress(content.encode())):
            table, matches = cell_annotation.read_counts(compressed, cells)
            assert table.shape == counts.shape and [match["key"] for match in matches] == expected
            assert (table.to_numpy() == counts.to_numpy()).all()


@pytest.mark.parametrize("name, target", [
    ("CD3", "cd3"), ("CD3E", "cd3"), ("CD19-1", "cd19"), ("Hu.CD16_3G8", "cd16"), ("anti-human/mouse_CD56_(NCAM)", "cd56"),
    ("CD20-AB", "cd20"), ("ADT_CD8a", "cd8"), ("CD4_TotalSeqB", "cd4"), ("AB_100004", "cd14|clone 4"), ("CD45", None),
    ("CD38", None), ("Mouse_IgG1_isotype", None), ("Hashtag_CD3", None), ("nCount_RNA", None)])
def test_names(cells, name, target):
    choices = cell_annotation._choices(cells)
    assert cell_annotation.match_name(name, choices, cell_annotation._choice_of_id(cells, choices)) == target


def test_antibody_list_matches_by_clone(cells, query):
    # A second clone against CD3, which was measured on no cell, and a second antibody with the first clone
    cells["antibodies"] += [["AB_200000", "CD3", "other clone"], ["AB_200001", "CD3", "clone 0"]]
    for name in ("AB_200000 (CD3)", "AB_200001 (CD3)"):
        cells["values"][name] = np.nan
    counts = query[0].rename(columns={"CD4": "my.CD4"}).assign(CD45=5)
    rrids = {"CD3": "AB_200001", "my-CD4": "RRID:AB_100001", "CD8": "AB_999999", "CD19": "AB_100003"}
    text = "Experiment,test\n\nAntibody table:,\n" + "".join(f"{name},{rrid}\n" for name, rrid in rrids.items()) + ",\n"
    _, matches = cell_annotation.read_counts(counts.to_csv().encode(), cells, text)
    found = dict(zip(counts.columns, matches))
    assert found["CD3"] == {"key": "cd3|clone 0", "rrid": "AB_200001"}
    assert found["my.CD4"]["key"] == "cd4|clone 1"                                # other spelling, "RRID:" in front
    assert found["CD8"] == {"key": "cd8", "rrid": "AB_999999"}                    # RRID not in the database: any clone
    assert found["CD14"] == {"key": None, "rrid": None}                           # not in the list
    assert cell_annotation._choices(cells)["cd3|clone 0"]["antibodies"] == [0, 9]

    reference = cell_annotation.reference_cells(cells, ["cd3|clone 0", "cd4|clone 1", "cd19|clone 3", "cd14"])
    assert set(reference.columns) == {"cd3|clone 0", "cd4|clone 1", "cd19|clone 3", "cd14", "idCL"}


def test_messages_for_unusable_antibody_lists(cells, query):
    content = query[0].to_csv().encode()
    for text, reason in (("Antibody table:\nCD3\n", "No antibodies"), ("abc,AB_100000\n", "do not fit")):
        with pytest.raises(ValueError, match=reason):
            cell_annotation.read_counts(content, cells, text)


def test_an_antibody_is_used_once(cells, query):
    counts = query[0].assign(CD3E=1)
    _, matches = cell_annotation.read_counts(counts.to_csv().encode(), cells)
    assert matches[-1]["key"] is None
    with pytest.raises(ValueError, match="same antibody"):
        cell_annotation.annotate_cells(cells, counts.to_csv().encode(), {**_choice(matches), 8: "cd3"})


@pytest.mark.parametrize("change, reason", [
    (lambda counts: counts + 0.5, "decimal"), (lambda counts: counts - 1000, "negative"),
    (lambda counts: counts.astype(float).replace(8, np.nan), "missing"), (lambda counts: counts[:50], "At least 200 cells"),
    (lambda counts: counts[TARGETS[:3]], "At least 5 antibodies")])
def test_messages_for_unusable_counts(cells, query, change, reason):
    content = change(query[0]).to_csv().encode()
    _, matches = cell_annotation.read_counts(content, cells)
    with pytest.raises(ValueError, match=reason):
        cell_annotation.annotate_cells(cells, content, _choice(matches))


def test_messages_for_unusable_files(cells):
    for content, reason in ((b"PK\x03\x04", "not a text table"), (b"hello\n1\n", "No columns"), (b"a,b\n1,2\n", "No antibody")):
        with pytest.raises(ValueError, match=reason):
            cell_annotation.read_counts(content, cells)


def test_fit_is_the_packages_fit(query):
    from immunopheno import models
    counts = query[0]["CD3"].to_numpy()
    fast, original = cell_annotation._fit_negative_binomials(counts), models._nb_mle_results(list(counts), "CD3")
    assert set(fast) == set(original)
    for n_components in (1, 2):
        assert fast[n_components]["aic"] == pytest.approx(original[n_components]["aic"], rel=1e-3)
    assert cell_annotation.data_processing._classify_cells_df({"CD3": fast}, query[0][["CD3"]]).mean().item() == pytest.approx(
        cell_annotation.data_processing._classify_cells_df({"CD3": original}, query[0][["CD3"]]).mean().item(), abs=0.01)


def test_browser_has_every_import():
    folder = Path(cell_annotation.__file__).parent
    available = IN_BROWSER | set(cell_annotation.MISSING_IN_BROWSER) | set(sys.stdlib_module_names)
    for name in SOURCE_FILES:
        for node in ast.parse((folder / f"{name}.py").read_text()).body:            # imports inside functions are not run
            if isinstance(node, ast.Import):
                assert {alias.name.split(".")[0] for alias in node.names} <= available, name
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] in available, name
            elif isinstance(node, ast.ImportFrom):
                imported = [node.module] if node.module else [alias.name for alias in node.names]
                assert set(imported) <= set(SOURCE_FILES), name


def test_stand_ins_replace_the_missing_modules():
    # The real libraries are loaded first: they would look for their browser versions
    code = ("import sys, joblib, pandas, scipy.optimize, scipy.stats, sklearn.mixture, statsmodels.api; "
            "sys.platform = 'emscripten'; from immunopheno import cell_annotation as c; "
            "assert all(isinstance(sys.modules[name], c._StandIn) for name in c.MISSING_IN_BROWSER)")
    subprocess.run([sys.executable, "-B", "-c", code], check=True, env={"PYTHONPATH": ":".join(sys.path)})
