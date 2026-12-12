"""Load a game's printings + reference images into the local database."""
import json
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import config, db
from .games import get_adapter


def _upsert(conn, game_id: str, p: dict) -> str:
    pid = f"{game_id}:{p['external_id']}"
    conn.execute(
        """INSERT INTO printings (id, game_id, external_id, card_key, name, set_code, set_name,
             collector_number, lang, rarity, finishes, image_url, prices, data)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(id) DO UPDATE SET
             name=excluded.name, set_name=excluded.set_name, rarity=excluded.rarity,
             finishes=excluded.finishes, image_url=excluded.image_url,
             prices=excluded.prices, data=excluded.data""",
        (pid, game_id, p["external_id"], p.get("card_key"), p["name"], p.get("set_code"),
         p.get("set_name"), p.get("collector_number"), p.get("lang", "en"), p.get("rarity"),
         json.dumps(p["finishes"]), p.get("image_url"), json.dumps(p.get("prices", {})),
         json.dumps(p.get("data", {}))),
    )
    return pid


def ingest(game_id: str, queries: list[str | None], limit: int | None = None,
           images: bool = True, workers: int = 8, log=print) -> int:
    """queries: Scryfall-style searches (or [None] for the full bulk catalogue)."""
    adapter = get_adapter(game_id)
    config.ensure_dirs()
    db.init_db()
    n = 0
    with db.session() as conn:
        conn.execute("INSERT OR IGNORE INTO games (id, name) VALUES (?,?)",
                     (game_id, adapter.profile.name))
        for q in queries:
            for p in adapter.iter_printings(q):
                _upsert(conn, game_id, p)
                n += 1
                if limit and n >= limit:
                    break
            log(f"  {q or 'bulk'}: {n} printings so far")
            if limit and n >= limit:
                break
    update_set_info(game_id, log=log)
    if images:
        download_images(game_id, workers=workers, log=log)
    return n


def update_set_info(game_id: str, log=print) -> None:
    """Attach each set's printed size ("/350" on the card) to its printings."""
    adapter = get_adapter(game_id)
    if not hasattr(adapter, "iter_set_info"):
        return
    n = 0
    with db.session() as conn:
        for st in adapter.iter_set_info():
            n += conn.execute(
                "UPDATE printings SET data = json_set(COALESCE(data,'{}'), '$.printed_size', ?, '$.set_card_count', ?) "
                "WHERE game_id=? AND set_code=?",
                (st["printed_size"], st["card_count"], game_id, st["set_code"])).rowcount
    log(f"  set info attached to {n} printings")


def download_images(game_id: str, workers: int = 8, log=print) -> None:
    out_dir = config.IMAGES_DIR / game_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with db.session() as conn:
        rows = conn.execute(
            "SELECT id, external_id, image_url FROM printings WHERE game_id=? AND image_url IS NOT NULL",
            (game_id,)).fetchall()
    todo = [r for r in rows if not (out_dir / f"{r['external_id']}.jpg").exists()]
    log(f"  downloading {len(todo)} images ({len(rows) - len(todo)} already cached)")

    headers = {"User-Agent": "JestersVault/0.1 (prototype)"}

    def fetch(client: httpx.Client, r) -> bool:
        path = out_dir / f"{r['external_id']}.jpg"
        for _ in range(3):
            try:
                resp = client.get(r["image_url"])
                resp.raise_for_status()
                path.write_bytes(resp.content)
                return True
            except httpx.HTTPError:
                continue
        return False

    with httpx.Client(headers=headers, timeout=30, follow_redirects=True) as client, \
            ThreadPoolExecutor(workers) as pool:
        ok = list(pool.map(lambda r: fetch(client, r), todo))
    log(f"  downloaded {sum(ok)}/{len(todo)}")

    with db.session() as conn:
        conn.executemany(
            "UPDATE printings SET image_path=? WHERE id=?",
            [(f"{game_id}/{r['external_id']}.jpg", r["id"]) for r in rows
             if (out_dir / f"{r['external_id']}.jpg").exists()])
