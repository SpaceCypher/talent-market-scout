import pytest

from cli import load_memory, parse_plan_reply, save_memory


def test_plan_reply_parsing():
    assert parse_plan_reply("approve") == {"action": "approve"}
    assert parse_plan_reply("Cancel") == {"action": "cancel"}
    assert parse_plan_reply("edit: Data Analyst; BI Analyst; target=40") == {
        "action": "edit", "titles": ["Data Analyst", "BI Analyst"], "target": "40"}
    assert parse_plan_reply("edit: BI Analyst") == {"action": "edit", "titles": ["BI Analyst"]}


def test_unrecognized_plan_reply_is_rejected_not_approved():
    for bad in ("no", "", "aprove", "maybe"):
        with pytest.raises(ValueError):
            parse_plan_reply(bad)


def test_cli_memory_round_trips_between_processes(tmp_path):
    path = tmp_path / "mem.json"
    store = load_memory(path)  # missing file -> empty
    store.put(("preferences", "csm"), "currency", {"currency": "USD", "local_ok": {"USD->INR": True}})
    save_memory(store, path)
    again = load_memory(path)
    assert again.get(("preferences", "csm"), "currency").value["local_ok"] == {"USD->INR": True}
