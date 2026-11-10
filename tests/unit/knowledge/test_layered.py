from pydantic import BaseModel

from myrmidon.knowledge.layered import LayeredStore


class Item(BaseModel):
    id: str
    layer: str | None = None
    scope: str | None = None
    values: dict[str, int] = {}


class Store(LayeredStore[Item]):
    model = Item
    kind = "item"
    dirname = "items"


def test_an_edited_file_is_read_again(tmp_path):
    (tmp_path / "a.yaml").write_text("id: a\nvalues: {nsteps: 1}\n")
    store = Store(builtin_path=tmp_path)
    assert store.get("a").values == {"nsteps": 1}
    (tmp_path / "a.yaml").write_text("id: a\nvalues: {nsteps: 1000}\n")
    assert store.get("a").values == {"nsteps": 1000}


def test_an_item_its_caller_changes_does_not_reach_the_next_caller(tmp_path):
    (tmp_path / "a.yaml").write_text("id: a\nvalues: {nsteps: 1}\n")
    store = Store(builtin_path=tmp_path)
    store.get("a").values["nsteps"] = 99
    assert store.get("a").values == {"nsteps": 1}
