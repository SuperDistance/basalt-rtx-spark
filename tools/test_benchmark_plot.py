"""The benchmark chart groups the project's packs beside the reference engines."""
from xml.etree import ElementTree

from benchmarks import plot


def headers(tmp_path, labels):
    path = tmp_path / "rates.svg"
    plot.bars("Decode", "tok/s", ["chat"], [(label, [10.0]) for label in labels], path)
    return [(item.attrib["y"], item.text) for item in ElementTree.parse(path).findall("{*}text")]


def test_one_project_column_gives_the_engine_its_own_line(tmp_path):
    items = headers(tmp_path, ["Engine with a long name (IQ3)", "Reference (Q4)"])
    assert ("63", "THIS PROJECT") in items
    assert ("84", "Engine with a long name") in items
    assert ("100", "IQ3") in items
    assert ("63", "REFERENCE ENGINES") in items
    assert ("84", "Reference") in items


def test_multiple_packs_still_share_a_heading(tmp_path):
    items = headers(tmp_path, ["Engine (IQ3)", "Engine (Q4)", "Reference (Q4)"])
    assert ("63", "THIS PROJECT · ENGINE") in items
    assert ("84", "IQ3") in items and ("84", "Q4") in items
    assert ("84", "Engine") not in items
