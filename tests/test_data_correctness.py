"""The December 2026 audit: files that loaded wrongly, crashed, or exported scripts that differed.

The central test here is :func:`test_generated_script_matches_the_app`: for every awkward file it
runs the exported script and compares its cleaned data with what the app shows.
"""

from __future__ import annotations

import datetime as dt
import json
import runpy
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import open_and_wait, wait_idle

from plotaviz.core import codegen, loader
from plotaviz.core.analysis import Analysis
from plotaviz.core.errors import PreprocessError
from plotaviz.core.preprocess import ColumnFilter, JoinDataset, NormalizeColumnNames, Pipeline
from plotaviz.core.profiler import profile, unit_number_mark
from plotaviz.core.session import Session
from plotaviz.ui.filter_panel import FilterPanel
from plotaviz.ui.join_dialog import JoinDialog

N = 40
ROWS = [{"city": ["Köln", "Rom"][i % 2], "price": i * 1.5} for i in range(N)]
FRAME = pd.DataFrame(ROWS)


def _text(encoding: str, sep: str = ",") -> Callable[[Path], None]:
    return lambda p: p.write_bytes(FRAME.to_csv(index=False, sep=sep).encode(encoding))


def _json(payload: object, encoding: str = "utf-8") -> Callable[[Path], None]:
    return lambda p: p.write_bytes(json.dumps(payload).encode(encoding))


def _lines(records: list[dict], encoding: str = "utf-8") -> Callable[[Path], None]:
    return lambda p: p.write_bytes("\n".join(map(json.dumps, records)).encode(encoding))


def _csv(header: str, row: Callable[[int], str]) -> Callable[[Path], None]:
    body = "\n".join([header, *(row(i) for i in range(N))])
    return lambda p: p.write_text(body, encoding="utf-8")


NESTED = [{"id": i, "geo": {"lat": i * 0.5, "name": "ab"[i % 2]}} for i in range(N)]
LISTS = [{"v": i * 2.5, "tags": ["a", "é"]} for i in range(N)]

FILES: dict[str, Callable[[Path], None]] = {
    "utf16.csv": _text("utf-16"),
    "utf16tab.txt": _text("utf-16", "\t"),
    "cp1252.csv": _text("cp1252"),
    "bom.csv": _text("utf-8-sig"),
    "bom.json": _json(ROWS, "utf-8-sig"),
    "wrapped.json": _json({"meta": 1, "data": ROWS}),
    "nested.json": _json(NESTED),
    "arrays.json": _json({c: FRAME[c].tolist() for c in FRAME}),
    "lists.json": _json(LISTS),
    "plain.ndjson": _lines(ROWS, "utf-8-sig"),
    "nested.ndjson": _lines(NESTED),
    "lists.ndjson": _lines(LISTS),
    "collide.csv": _csv("Total Sales,total_sales,b", lambda i: f"{i * 7},x{i % 3},{i % 3}"),
    "scripts.csv": _csv("Größe,名前,দাম,%", lambda i: f"{i * 7},{i % 3},{i * 1.5},{i * 3}"),
    "inf.csv": _csv("a,b", lambda i: f"{i * 7},{'inf' if i == 5 else i * 1.5}"),
    "money.csv": _csv("item,price,pct", lambda i: f'i{i % 4},"${i + 1},{i:03d}.50",{i}%'),
    "euro.csv": _csv("item;price", lambda i: f"i{i % 4};1.{i:03d},50 €"),
    "years.xlsx": lambda p: pd.DataFrame(
        {2023: np.arange(N) * 7, 2024: np.arange(N) * 1.5, "n": ["a", "b"] * (N // 2)}
    ).to_excel(p, index=False),
    "decimal.parquet": lambda p: pd.DataFrame(
        {
            "amount": [Decimal(i) / 4 for i in range(N)],
            "day": [dt.date(2024, 1, 1) + dt.timedelta(i) for i in range(N)],
            "parts": [[i, i + 1] for i in range(N)],
        }
    ).to_parquet(p),
}


@pytest.fixture
def make(tmp_path: Path) -> Callable[[str], Path]:
    def build(name: str) -> Path:
        FILES[name](tmp_path / name)
        return tmp_path / name

    return build


def _run_script(analysis: Analysis, folder: Path, flavour: str = "matplotlib") -> pd.DataFrame:
    script = codegen.write(folder / "script.py", analysis.generate_code(flavour=flavour))
    module = runpy.run_path(str(script), run_name="generated")
    frame = module["preprocess"](module["load"]())
    module["build_chart"](frame)
    return frame


@pytest.mark.parametrize("flavour", codegen.FLAVOURS)
@pytest.mark.parametrize("name", FILES)
def test_generated_script_matches_the_app(name, flavour, make, tmp_path) -> None:
    import matplotlib.pyplot as plt

    analysis = Analysis.from_file(make(name))
    analysis.figure_plotly()
    frame = _run_script(analysis, tmp_path, flavour)
    plt.close("all")
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), analysis.df.reset_index(drop=True), check_dtype=False
    )


# ---------------------------------------------------------------------------- loading


@pytest.mark.parametrize("name", ["utf16.csv", "utf16tab.txt", "cp1252.csv", "bom.json"])
def test_encodings_are_read_correctly(name, make) -> None:
    pd.testing.assert_frame_equal(loader.load(make(name)).df, FRAME, check_dtype=False)


def test_windows_punctuation_survives(tmp_path: Path) -> None:
    target = tmp_path / "quotes.csv"
    target.write_bytes("name,v\n“Köln” €5,1\n".encode("cp1252"))
    assert loader.load(target).df["name"][0] == "“Köln” €5"


@pytest.mark.parametrize("encoding", ["utf-16", "cp1252"])
def test_large_files_that_are_not_utf8_are_still_sampled(encoding, tmp_path: Path) -> None:
    target = tmp_path / "big.csv"
    frame = pd.DataFrame({"city": ["Köln"] * 500, "v": range(500)})
    target.write_bytes(frame.to_csv(index=False).rstrip("\n").encode(encoding))
    result = loader.load(target, large_file_mb=0.0, sample_rows=50)
    assert (result.sampled, result.total_rows, len(result.df)) == (True, 500, 50)
    assert set(result.df["city"]) == {"Köln"}


def test_large_nested_ndjson_is_flattened_too(make) -> None:
    result = loader.load(make("nested.ndjson"), large_file_mb=0.0, sample_rows=10)
    assert result.sampled
    assert {"geo.lat", "geo.name"} <= set(result.df.columns)


def test_nested_cells_become_text(make) -> None:
    result = loader.load(make("lists.json"))
    assert result.df["tags"][0] == '["a", "é"]'
    assert any("JSON text" in note for note in result.notes)


# ---------------------------------------------------------------------------- column names


def test_letters_outside_ascii_are_kept(make) -> None:
    columns = list(Analysis.from_file(make("scripts.csv")).df.columns)
    assert columns[:4] == ["größe", "名前", "দাম", "column"]
    decomposed = "Gro\u0308ße"  # how macOS stores it
    assert NormalizeColumnNames.normalize(decomposed, keep_unicode=True) == "größe"


def test_colliding_names_each_get_their_own_type(make) -> None:
    analysis = Analysis.from_file(make("collide.csv"))
    assert analysis.inferred_types["total_sales"] == "numeric"
    assert analysis.inferred_types["total_sales_2"] == "categorical"


def test_numeric_headers_become_text(make) -> None:
    assert list(Analysis.from_file(make("years.xlsx")).df.columns)[:3] == ["2023", "2024", "n"]


def test_sessions_from_before_keep_their_column_names(make, tmp_path) -> None:
    """A 0.3.0 session has no ``keep_unicode``; its chart and filters use the old names."""
    analysis = Analysis.from_file(make("scripts.csv"))
    payload = analysis.to_session().to_dict()
    payload["version"] = 1
    payload["pipeline"] = [
        {"kind": "normalize_columns", "enabled": True},
        {"kind": "coerce_types", "types": {"gr_e": "numeric"}},
        {"kind": "column_filter", "column": "gr_e", "op": "between", "value": [7, 70]},
    ]
    payload["chart"] = {"chart": "histogram", "x": "gr_e"}
    target = tmp_path / "old.pviz"
    target.write_text(json.dumps(payload), encoding="utf-8")

    restored, warning = Analysis.from_session(Session.load(target))
    assert warning is None
    assert restored.spec is not None and restored.spec.x == "gr_e"
    assert len(restored.df) == 10


# ---------------------------------------------------------------------------- numbers


@pytest.mark.parametrize(
    ("values", "mark"),
    [
        (["$1,250.50", "$3.00"], "."),
        (["-$5.00", "$-6.25"], "."),
        (["$1,250", "$12,000"], "."),
        (["₹12,34,567", "₹5"], "."),
        (["$1.50", "$2.25"], "."),
        (["$50.000", "$1.250.000"], ","),
        (["$50.000", "$75.000"], None),  # fifty thousand pesos, or fifty dollars?
        (["₫50.000", "₫5"], None),
        (["12%", "7.5 %"], "."),
        (["1.250,50 €", "3 €"], ","),
        (["€5", "€70"], "."),
        (["€1,250", "€3,000"], None),  # 1250 or 1.25? leave it visible
        (["$5", "€5"], None),  # adding different currencies means nothing
        (["1,250", "3,000"], None),  # no unit: the loader's decision
        (["5 kg", "6 kg"], None),
        (["$5", "call us", "ask"], None),
    ],
)
def test_unit_number_mark(values, mark) -> None:
    assert unit_number_mark(pd.Series(values)) == mark


def test_money_and_percent_columns_are_numbers(make) -> None:
    analysis = Analysis.from_file(make("money.csv"))
    assert analysis.df["price"].iloc[2] == 3002.5
    assert analysis.df["pct"].iloc[7] == 7
    assert Analysis.from_file(make("euro.csv")).df["price"].iloc[3] == 1003.5


def test_unreadable_amounts_are_reported(tmp_path: Path) -> None:
    target = tmp_path / "m.csv"
    target.write_text("price\n" + "\n".join(f"${i}.25" for i in range(99)) + "\non request\n")
    analysis = Analysis.from_file(target)
    assert analysis.df["price"].isna().sum() == 1
    assert "1 value(s) in them are not numbers" in analysis.result.cleaning_report()


def test_type_override_survives_a_round_trip(make) -> None:
    analysis = Analysis.from_file(make("money.csv"))
    analysis.set_type_overrides({"price": "text"})
    assert analysis.df["price"].iloc[2] == "$3,002.50"
    analysis.set_type_overrides({})
    assert analysis.df["price"].iloc[2] == 3002.5


def test_infinity_is_missing_and_reported(make) -> None:
    analysis = Analysis.from_file(make("inf.csv"))
    assert analysis.df["b"].isna().sum() == 1
    assert "1 infinite value(s) in b" in analysis.result.cleaning_report()


def test_decimals_are_numeric(make) -> None:
    analysis = Analysis.from_file(make("decimal.parquet"))
    assert analysis.profile.columns["amount"].role == "numeric"


# ---------------------------------------------------------------------------- filters


def test_sampled_profile_still_knows_the_real_bounds() -> None:
    frame = pd.DataFrame(
        {
            "v": np.arange(1000.0),
            "when": pd.date_range("2024-01-01", periods=1000),
            "g": ["common"] * 999 + ["rare"],
        }
    )
    columns = profile(frame, sample_rows=20).columns
    assert (columns["v"].stats["min"], columns["v"].stats["max"]) == (0.0, 999.0)
    assert columns["when"].stats["max"] == frame["when"].max().isoformat()
    assert dict(columns["g"].top_values) == {"common": 999, "rare": 1}


@pytest.fixture
def names_panel(qtbot) -> FilterPanel:
    panel = FilterPanel()
    qtbot.addWidget(panel)
    frame = pd.DataFrame({"name": [f"Person {i} (x)" for i in range(300)], "v": range(300)})
    panel.set_profile(profile(frame))
    return panel


def test_text_search_filter(qtbot, names_panel: FilterPanel) -> None:
    with qtbot.waitSignal(names_panel.filters_changed, timeout=3000) as blocker:
        names_panel._search["name"].setText("person 29")
    (step,) = blocker.args[0]
    frame = pd.DataFrame({"name": ["Person 29 (x)", "PERSON 290", "Person 3", None]})
    assert len(step.apply(frame)[0]) == 2
    namespace = {"df": frame, "pd": pd}
    exec("\n".join(step.to_code()), namespace)
    assert len(namespace["df"]) == 2
    literal = ColumnFilter("name", "contains", "(x)")  # not a regular expression
    assert len(literal.apply(frame)[0]) == 1

    names_panel.set_filters([step])
    assert [s.to_dict() for s in names_panel.filters()] == [step.to_dict()]
    names_panel.clear()
    assert names_panel.filters() == []


def test_filters_without_a_widget_are_not_dropped(names_panel: FilterPanel) -> None:
    odd = ColumnFilter("name", "in", ["Person 1 (x)"])
    names_panel.set_filters([odd])
    names_panel._search["name"].setText("person")
    assert odd in names_panel.filters()
    names_panel.clear()
    assert names_panel.filters() == []


def test_reopened_session_keeps_every_filter(qtbot, window, tmp_path) -> None:
    """The panel was built from the filtered data, so a restored filter looked like "everything
    selected" and vanished as soon as another filter changed."""
    data = tmp_path / "d.csv"
    pd.DataFrame(
        {
            "region": ["north", "south", "east"] * 200,
            "name": [f"Person {i}" for i in range(600)],
            "v": np.arange(600) * 1.5,
            "w": np.arange(600) * 2.5,
        }
    ).to_csv(data, index=False)
    analysis = Analysis.from_file(data)
    saved_filters = [
        ColumnFilter("v", "between", [150.0, 600.0]),
        ColumnFilter("region", "in", ["north"]),
        ColumnFilter("name", "contains", "person 1"),
    ]
    analysis.set_filters(saved_filters)
    open_and_wait(qtbot, window, analysis.to_session().save(tmp_path / "s.pviz"))

    panel = window.filter_panel
    expected = [step.to_dict() for step in saved_filters]
    assert [step.to_dict() for step in panel.filters()] == expected
    assert panel._categorical["region"].count() == 3
    assert panel._search["name"].text() == "person 1"

    low, _ = panel._numeric["w"]
    with qtbot.waitSignal(panel.filters_changed, timeout=3000):
        low.setValue(400.0)
    wait_idle(qtbot, window)
    kept = [step.to_dict() for step in window.analysis.pipeline.filters]
    assert len(kept) == 4
    assert all(step in kept for step in expected)


# ---------------------------------------------------------------------------- joins


@pytest.fixture
def orders(tmp_path: Path) -> tuple[Path, Path]:
    left, right = tmp_path / "orders.csv", tmp_path / "customers.csv"
    pd.DataFrame({"customer_ref": [1, 2, 3] * 10, "total": np.arange(30) * 1.5}).to_csv(
        left, index=False
    )
    # `customer_ref` here is something else, and must not collide with the renamed key.
    text = "Id;Größe;customer_ref\n1;1,5;x\n2;2,5;y\n3;3,5;z\n"
    right.write_bytes(text.encode("cp1252"))
    return left, right


def test_join_on_different_names(orders, tmp_path) -> None:
    left, right = orders
    analysis = Analysis.from_file(left)
    analysis.join_dataset(right, ["customer_ref"], right_on=["id"])
    assert list(analysis.df["größe"].head(3)) == [1.5, 2.5, 3.5]
    assert list(analysis.df["customer_ref_right"].head(3)) == ["x", "y", "z"]

    # The script reads the second file as the app did: its encoding and decimal comma included.
    frame = _run_script(analysis, tmp_path)
    pd.testing.assert_frame_equal(frame, analysis.df, check_dtype=False)

    saved = analysis.to_session().save(tmp_path / "s.pviz")
    restored, _ = Analysis.from_session(Session.load(saved))
    pd.testing.assert_frame_equal(restored.df, analysis.df)
    analysis.undo()
    assert "größe" not in analysis.df.columns


def test_join_key_errors(orders) -> None:
    left, right = orders
    with pytest.raises(PreprocessError, match="not in the second dataset"):
        Analysis.from_file(left).join_dataset(right, ["customer_ref"], right_on=["nope"])
    with pytest.raises(PreprocessError, match="same number"):
        JoinDataset(str(right), ["a", "b"], right_on=["id"])


def test_old_join_steps_still_load(orders) -> None:
    _, right = orders
    old = {"kind": "join_dataset", "path": str(right), "on": ["customer_ref"], "how": "left"}
    (step,) = Pipeline.from_list([old]).steps
    assert "gr_e" in step.other().columns


def test_join_dialog_matches_different_names(qtbot, orders) -> None:
    left, right = orders
    analysis = Analysis.from_file(left)
    dialog = JoinDialog(analysis.join_base(), keep_unicode=True)
    qtbot.addWidget(dialog)
    dialog.set_file(right)
    dialog.keys_list.clearSelection()
    dialog.left_combo.setCurrentText("customer_ref")
    dialog.right_combo.setCurrentText("id")
    dialog.pair_button.click()
    assert "30 of 30 rows" in dialog.preview_label.text()
    values = dialog.result_values()
    assert (values["on"], values["right_on"]) == (["customer_ref"], ["id"])
