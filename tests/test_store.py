"""Tests voor store/database.py."""

from cortexbot.store.database import Database


async def test_connect_creates_tables(db: Database):
    tables = await db.query(
        "sqlite_master",
        where="type = 'table'",
    )
    table_names = {t["name"] for t in tables}
    assert "memories" in table_names
    assert "cycles" in table_names
    assert "strategies" in table_names
    assert "audit_log" in table_names
    assert "budget_log" in table_names


async def test_insert_and_query(db: Database):
    await db.insert("memories", {
        "id": "test1",
        "content": "test geheugen",
        "layer": "short_term",
    })

    rows = await db.query("memories", where="id = ?", params=("test1",))
    assert len(rows) == 1
    assert rows[0]["content"] == "test geheugen"


async def test_count(db: Database):
    assert await db.count("memories") == 0

    await db.insert("memories", {
        "id": "m1",
        "content": "eerste",
        "layer": "short_term",
    })
    await db.insert("memories", {
        "id": "m2",
        "content": "tweede",
        "layer": "long_term",
    })

    assert await db.count("memories") == 2
    assert await db.count("memories", "layer = ?", ("short_term",)) == 1


async def test_fetch_one(db: Database):
    await db.insert("memories", {
        "id": "m1",
        "content": "alleen deze",
        "layer": "short_term",
    })

    row = await db.fetch_one("SELECT * FROM memories WHERE id = ?", ("m1",))
    assert row is not None
    assert row["content"] == "alleen deze"

    missing = await db.fetch_one("SELECT * FROM memories WHERE id = ?", ("nope",))
    assert missing is None


async def test_upsert(db: Database):
    await db.insert("memories", {
        "id": "m1",
        "content": "versie 1",
        "layer": "short_term",
    })
    await db.insert("memories", {
        "id": "m1",
        "content": "versie 2",
        "layer": "short_term",
    })

    rows = await db.query("memories", where="id = ?", params=("m1",))
    assert len(rows) == 1
    assert rows[0]["content"] == "versie 2"
