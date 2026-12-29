"""Tests of the decision tree behind optimal_antibody_panel() and of its gating plot."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from immunopheno.connect import ImmunoPhenoDB_Connect, _prune_tree, _purity_and_yield
from immunopheno.dt_cart import CART

N_CELLS = 200                          # cells per cell type


@pytest.fixture
def reference() -> pd.DataFrame:
    """Three cell types, separated by antibodies A and B; C is noise. (600 cells, 3 antibodies + idCL)"""
    generator = np.random.default_rng(0)
    levels = pd.DataFrame(generator.normal(0, 1, (3 * N_CELLS, 3)), columns=["A", "B", "C"])
    levels["idCL"] = np.repeat(["type 1", "type 2", "Other"], N_CELLS)
    levels.loc[levels["idCL"] == "type 1", "A"] += 3
    levels.loc[levels["idCL"] == "type 2", "B"] += 3
    return levels


def fit_pruned(levels: pd.DataFrame, panel_size: int) -> CART:
    """Fit and prune a tree in the same way as optimal_antibody_panel()."""
    cart = CART(data=levels.drop(columns="idCL"), label=levels[["idCL"]])
    cart.generate_tree2(k=panel_size, random_state=0)
    _prune_tree(cart.tree.tree_)
    return cart


def connection_without_server(levels: pd.DataFrame, monkeypatch) -> ImmunoPhenoDB_Connect:
    """A connection that uses `levels` instead of asking the database."""
    connection = ImmunoPhenoDB_Connect.__new__(ImmunoPhenoDB_Connect)
    monkeypatch.setattr(connection, "_antibody_panel", lambda **options: levels, raising=False)
    return connection


@pytest.mark.parametrize("panel_size", [2, 3])
def test_purity_and_yield_match_counted_cells(reference, panel_size):
    cart = fit_pruned(reference, panel_size)
    data, labels = reference.drop(columns="idCL"), reference["idCL"]
    metrics = _purity_and_yield(cart.tree, data, labels)

    predicted, leaves = cart.tree.predict(data), cart.tree.apply(data)
    assert set(metrics) == set(leaves)
    for leaf, (purity, yield_value) in metrics.items():
        cell_type = predicted[leaves == leaf][0]
        n_correct = ((leaves == leaf) & (labels == cell_type)).sum()
        assert purity == pytest.approx(n_correct / (leaves == leaf).sum())
        assert yield_value == pytest.approx(n_correct / N_CELLS)


def test_panel_reports_purity_and_yield_as_fractions(reference, monkeypatch):
    connection = connection_without_server(reference, monkeypatch)
    _, strategies = connection.optimal_antibody_panel(target=["type 1", "type 2"], panel_size=2, shift=0)
    for strategy in strategies.values():
        assert 0.5 < strategy["purity"] <= 1
        assert 0 < strategy["yield"] <= 1


def test_impossible_panel_size_gives_clear_error(reference, monkeypatch):
    connection = connection_without_server(reference, monkeypatch)
    with pytest.raises(Exception, match="No decision tree with exactly 4 antibodies"):
        connection.optimal_antibody_panel(target=["type 1", "type 2"], panel_size=4, shift=0)


@pytest.fixture
def cart_with_removed_gate() -> CART:
    """Tree with three gates (Other, type 1, type 1), of which pruning joins the last two."""
    levels = pd.DataFrame({"A": np.repeat([0.0, 1.0, 2.0], 100), "B": 0.0})
    labels = ["Other"] * 100 + ["type 1"] * 70 + ["Other"] * 30 + ["type 1"] * 100
    cart = CART(data=levels, label=pd.DataFrame({"idCL": labels}))
    cart.tree = DecisionTreeClassifier(max_leaf_nodes=3, random_state=0).fit(cart.data, cart.label)
    assert len(np.unique(cart.tree.apply(cart.data))) == 3
    _prune_tree(cart.tree.tree_)
    return cart


def test_joined_gate_has_correct_purity_and_yield(cart_with_removed_gate):
    cart = cart_with_removed_gate
    metrics = _purity_and_yield(cart.tree, cart.data, cart.label["idCL"])
    assert sorted(metrics.values()) == [pytest.approx((170 / 200, 1)), pytest.approx((1, 100 / 130))]


def test_gating_plot_has_one_row_per_gate(cart_with_removed_gate, monkeypatch):
    shape = {}
    monkeypatch.setattr(cart_with_removed_gate, "static_gating_plot",
                        lambda rows, columns, *others: shape.update(rows=rows))
    cart_with_removed_gate.generate_gating_plot()
    assert shape["rows"] == 2


def test_gating_plot_is_drawn(reference):
    assert fit_pruned(reference, panel_size=2).generate_gating_plot() is not None


@pytest.mark.parametrize("plot_name", ["interactive_gating_plot", "create_dash_gating_plot_app"])
def test_interactive_plots_are_built(reference, monkeypatch, plot_name):
    monkeypatch.setattr("immunopheno.dt_cart.pyo.plot", lambda *arguments, **options: None)    # no file, no browser
    cart = fit_pruned(reference, panel_size=2)
    built = []
    original = getattr(cart, plot_name)
    monkeypatch.setattr(cart, plot_name, lambda *arguments: built.append(original(*arguments)) or type(
        "App", (), {"run": lambda self, **options: None})())
    cart.generate_gating_plot(plot_option=2 if plot_name == "interactive_gating_plot" else 3)
    assert len(built) == 1


@pytest.mark.parametrize("setting, expected", [(None, "127.0.0.1"), ("0.0.0.0", "0.0.0.0")])
def test_interactive_plot_address(reference, monkeypatch, setting, expected):
    if setting is None:
        monkeypatch.delenv("IMMUNOPHENO_PLOT_HOST", raising=False)
    else:
        monkeypatch.setenv("IMMUNOPHENO_PLOT_HOST", setting)
    used = {}

    class App:
        def run(self, **options):
            used.update(options)

    cart = fit_pruned(reference, panel_size=2)
    monkeypatch.setattr(cart, "create_dash_gating_plot_app", lambda *arguments: App())
    cart.generate_gating_plot(plot_option=3)
    assert used["host"] == expected
