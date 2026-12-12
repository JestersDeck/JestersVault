"""JestersVault API. Run on the PC; the desktop UI and the phone both talk to it.

Flow: a device uploads a photo -> server recognises it -> the scan lands in the *inbox* as
'pending' with ranked candidates. Nothing enters the collection until the user commits it
(from phone or desktop) -- that's the "on my request" sync.
"""
import csv
import io
import json
import socket
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import config, db
from ..games import ADAPTERS, get_profile
from ..vision.index import CardIndex
from ..vision.matcher import Matcher

STATIC = Path(__file__).parent / "static"
_matchers: dict[str, Matcher] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    config.ensure_dirs()
    config.get_token()
    db.init_db()
    with db.session() as c:
        for g in ADAPTERS.values():
            c.execute("INSERT OR IGNORE INTO games (id, name) VALUES (?,?)", (g.profile.id, g.profile.name))
    yield


app = FastAPI(title="JestersVault", version="0.1.0", lifespan=lifespan)


# ------------------------------------------------------------------ auth
def auth(request: Request) -> str:
    """Returns owner_id. Today everything is the single local owner; the hook for real
    accounts later is here (swap the token check for a session/JWT and return the user id)."""
    host = request.client.host if request.client else ""
    if config.LOOPBACK_BYPASS and host in ("127.0.0.1", "::1", "testclient"):
        return "local"
    tok = request.headers.get("x-token") or request.query_params.get("token")
    if tok and tok == config.get_token():
        return "local"
    raise HTTPException(401, "Missing or wrong token. Open the pairing link from the desktop app.")


def matcher(game: str) -> Matcher:
    if game not in ADAPTERS:
        raise HTTPException(404, f"Unknown game {game!r}")
    if game not in _matchers:
        try:
            _matchers[game] = Matcher(game)
        except RuntimeError as e:
            raise HTTPException(503, str(e))
    return _matchers[game]


# ------------------------------------------------------------------ meta
@app.get("/api/health")
def health():
    with db.session() as c:
        n = c.execute("SELECT COUNT(*) FROM printings").fetchone()[0]
    return {"ok": True, "printings": n,
            "games": [{"id": g.profile.id, "name": g.profile.name,
                       "indexed": CardIndex.load(g.profile.id) is not None,
                       "finishes": g.profile.finishes, "conditions": g.profile.conditions}
                      for g in ADAPTERS.values()]}


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


@app.get("/api/pair")
def pair(request: Request, _=Depends(auth)):
    port = request.url.port or 8000
    url = f"http://{lan_ip()}:{port}/?token={config.get_token()}"
    return {"url": url}


@app.get("/api/pair/qr.svg")
def pair_qr(request: Request, _=Depends(auth)):
    import qrcode, qrcode.image.svg
    img = qrcode.make(pair(request)["url"], image_factory=qrcode.image.svg.SvgPathImage, box_size=8)
    buf = io.BytesIO(); img.save(buf)
    return Response(buf.getvalue(), media_type="image/svg+xml")


# ------------------------------------------------------------------ catalogue
@app.get("/api/printings/search")
def search_printings(q: str, game: str = "mtg", limit: int = 20, _=Depends(auth)):
    like = "%" + q.replace("%", "").strip() + "%"
    with db.session() as c:
        rows = c.execute(
            """SELECT * FROM printings WHERE game_id=? AND name LIKE ? COLLATE NOCASE
               ORDER BY name, json_extract(data,'$.released_at') DESC LIMIT ?""",
            (game, like, min(limit, 100))).fetchall()
    return [db.printing_row(r) for r in rows]


@app.get("/api/printings/{pid:path}")
def get_printing(pid: str, _=Depends(auth)):
    with db.session() as c:
        r = c.execute("SELECT * FROM printings WHERE id=?", (pid,)).fetchone()
    if not r:
        raise HTTPException(404)
    return db.printing_row(r)


# ------------------------------------------------------------------ scans (inbox)
def _scan_out(row) -> dict:
    d = dict(row)
    d["result"] = db.jloads(d["result"], {})
    d["image_url"] = f"/api/scans/{d['id']}/image"
    d["card_url"] = f"/api/scans/{d['id']}/card"
    return d


@app.post("/api/scans")
async def upload_scan(file: UploadFile = File(...), game: str = Form("mtg"),
                      device: str = Form("unknown"), owner: str = Depends(auth)):
    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read that image")
    return _recognise_and_store(img, raw, game, device, owner)


def _recognise_and_store(img, raw: bytes, game: str, device: str, owner: str) -> dict:
    res = matcher(game).identify(img)
    sid = uuid.uuid4().hex
    img_path, card_path = f"{sid}.jpg", f"{sid}_card.jpg"
    (config.SCANS_DIR / img_path).write_bytes(raw)
    cv2.imwrite(str(config.SCANS_DIR / card_path), res.card, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with db.session() as c:
        c.execute("""INSERT INTO scans (id, owner_id, device_name, game_id, image_path, card_path, detected, result)
                     VALUES (?,?,?,?,?,?,?,?)""",
                  (sid, owner, device, game, img_path, card_path, int(res.detection.found),
                   json.dumps(res.to_dict())))
        row = c.execute("SELECT * FROM scans WHERE id=?", (sid,)).fetchone()
    return _scan_out(row)


@app.get("/api/scans")
def list_scans(status: str = "pending", owner: str = Depends(auth)):
    with db.session() as c:
        rows = c.execute("SELECT * FROM scans WHERE owner_id=? AND status=? ORDER BY created_at, rowid",
                         (owner, status)).fetchall()
    return [_scan_out(r) for r in rows]


def _scan_file(sid: str, col: str, owner: str):
    with db.session() as c:
        r = c.execute(f"SELECT {col} FROM scans WHERE id=? AND owner_id=?", (sid, owner)).fetchone()
    if not r:
        raise HTTPException(404)
    return FileResponse(config.SCANS_DIR / r[0], media_type="image/jpeg")


@app.get("/api/scans/{sid}/image")
def scan_image(sid: str, owner: str = Depends(auth)):
    return _scan_file(sid, "image_path", owner)


@app.get("/api/scans/{sid}/card")
def scan_card(sid: str, owner: str = Depends(auth)):
    return _scan_file(sid, "card_path", owner)


class Commit(BaseModel):
    printing_id: str
    finish: str = "nonfoil"
    condition: str = "NM"
    qty: int = 1
    language: str = "en"


def _add_to_collection(c, owner: str, printing_id: str, finish: str, condition: str,
                       qty: int, language: str, source: str) -> int:
    p = c.execute("SELECT finishes FROM printings WHERE id=?", (printing_id,)).fetchone()
    if not p:
        raise HTTPException(404, "Unknown printing")
    if finish not in db.jloads(p["finishes"], []):
        raise HTTPException(400, f"This printing does not exist in finish {finish!r}")
    if qty < 1:
        raise HTTPException(400, "qty must be >= 1")
    c.execute("""INSERT INTO collection_items (owner_id, printing_id, finish, condition, language, qty, source)
                 VALUES (?,?,?,?,?,?,?)
                 ON CONFLICT(owner_id, printing_id, finish, condition, language)
                 DO UPDATE SET qty = qty + excluded.qty""",
              (owner, printing_id, finish, condition, language, qty, source))
    return c.execute("""SELECT id FROM collection_items WHERE owner_id=? AND printing_id=? AND finish=?
                        AND condition=? AND language=?""",
                     (owner, printing_id, finish, condition, language)).fetchone()[0]


def _record_outcome(c, scan, owner: str, printing_id: str, finish: str) -> None:
    """Compare what the app predicted with what the user confirmed. Both outcomes are kept:
    corrections show where checks failed, confirmations show how often each one is right."""
    r = db.jloads(scan["result"], {})
    cands = r.get("candidates") or []
    pred = cands[0] if cands else None
    pred_finish = (r.get("finish") or {}).get("finish")
    actual = c.execute("SELECT card_key FROM printings WHERE id=?", (printing_id,)).fetchone()
    card_wrong = bool(pred) and pred["card_key"] != actual["card_key"]
    printing_wrong = bool(pred) and pred["id"] != printing_id
    finish_wrong = pred_finish is not None and pred_finish != finish
    if not pred:
        kind = "no_prediction"
    elif card_wrong:
        kind = "wrong_card"
    elif printing_wrong:
        kind = "wrong_printing"
    elif finish_wrong:
        kind = "wrong_finish"
    else:
        kind = "confirmed"
    c.execute("""INSERT OR REPLACE INTO corrections (owner_id, scan_id, game_id, kind, card_wrong, printing_wrong,
                   finish_wrong, predicted_printing_id, actual_printing_id, predicted_finish, actual_finish, was_confident)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
              (owner, scan["id"], scan["game_id"], kind, int(card_wrong), int(printing_wrong), int(finish_wrong),
               pred["id"] if pred else None, printing_id, pred_finish, finish, int(bool(r.get("confident")))))


@app.get("/api/corrections")
def list_corrections(kind: str | None = None, owner: str = Depends(auth)):
    sql, args = "SELECT * FROM corrections WHERE owner_id=?", [owner]
    if kind:
        sql += " AND kind=?"; args.append(kind)
    with db.session() as c:
        rows = c.execute(sql + " ORDER BY id DESC LIMIT 500", args).fetchall()
    return [{**dict(r), "diagnosis": db.jloads(r["diagnosis"])} for r in rows]


@app.post("/api/scans/{sid}/commit")
def commit_scan(sid: str, body: Commit, owner: str = Depends(auth)):
    with db.session() as c:
        s = c.execute("SELECT * FROM scans WHERE id=? AND owner_id=?", (sid, owner)).fetchone()
        if not s:
            raise HTTPException(404)
        if s["status"] != "pending":
            raise HTTPException(409, f"Scan already {s['status']}")
        item = _add_to_collection(c, owner, body.printing_id, body.finish, body.condition,
                                  body.qty, body.language, s["device_name"])
        c.execute("""UPDATE scans SET status='committed', item_id=?, final_printing_id=?, final_finish=?
                     WHERE id=?""", (item, body.printing_id, body.finish, sid))
        _record_outcome(c, s, owner, body.printing_id, body.finish)
    return {"ok": True, "item_id": item}


@app.post("/api/scans/{sid}/reject")
def reject_scan(sid: str, owner: str = Depends(auth)):
    with db.session() as c:
        n = c.execute("UPDATE scans SET status='rejected' WHERE id=? AND owner_id=? AND status='pending'",
                      (sid, owner)).rowcount
    if not n:
        raise HTTPException(404, "No such pending scan")
    return {"ok": True}


@app.post("/api/scans/commit_confident")
def commit_confident(owner: str = Depends(auth)):
    """Bulk-accept every pending scan the engine is sure about, using its top guess."""
    done = 0
    with db.session() as c:
        for s in c.execute("SELECT * FROM scans WHERE owner_id=? AND status='pending'", (owner,)).fetchall():
            r = db.jloads(s["result"], {})
            fin = r.get("finish") or {}
            if not r.get("confident") or not r.get("candidates"):
                continue
            if fin.get("confidence", 0) < 0.8:     # foil-vs-nonfoil is a coin flip: leave for a human
                continue
            top = r["candidates"][0]
            item = _add_to_collection(c, owner, top["id"], fin["finish"], "NM", 1, "en", s["device_name"])
            c.execute("UPDATE scans SET status='committed', item_id=?, final_printing_id=?, final_finish=? WHERE id=?",
                      (item, top["id"], fin["finish"], s["id"]))
            _record_outcome(c, s, owner, top["id"], fin["finish"])
            done += 1
    return {"committed": done}


# ------------------------------------------------------------------ collection
def _price(prices: dict, finish: str) -> float | None:
    key = {"nonfoil": "usd", "foil": "usd_foil", "etched": "usd_etched"}.get(finish, "usd")
    v = (prices or {}).get(key)
    return float(v) if v else None


@app.get("/api/collection")
def collection(q: str = "", owner: str = Depends(auth)):
    sql = """SELECT ci.*, p.name, p.set_code, p.set_name, p.collector_number, p.rarity, p.prices,
                    p.image_path, p.game_id
             FROM collection_items ci JOIN printings p ON p.id = ci.printing_id
             WHERE ci.owner_id=?"""
    args: list = [owner]
    if q:
        sql += " AND p.name LIKE ? COLLATE NOCASE"; args.append(f"%{q}%")
    sql += " ORDER BY p.name COLLATE NOCASE, p.set_code"
    with db.session() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["prices"] = db.jloads(d["prices"], {})
        d["unit_price"] = _price(d["prices"], d["finish"])
        d["local_image"] = "/images/" + d["image_path"] if d.get("image_path") else None
        out.append(d)
    return out


@app.get("/api/collection/stats")
def stats(owner: str = Depends(auth)):
    items = collection(owner=owner)
    return {"unique": len(items), "cards": sum(i["qty"] for i in items),
            "value_usd": round(sum((i["unit_price"] or 0) * i["qty"] for i in items), 2),
            "unpriced": sum(1 for i in items if i["unit_price"] is None)}


class ItemAdd(Commit):
    pass


class ItemPatch(BaseModel):
    qty: int | None = None
    condition: str | None = None
    finish: str | None = None


@app.post("/api/collection")
def add_item(body: ItemAdd, owner: str = Depends(auth)):
    with db.session() as c:
        return {"item_id": _add_to_collection(c, owner, body.printing_id, body.finish, body.condition,
                                              body.qty, body.language, "manual")}


@app.patch("/api/collection/{item_id}")
def patch_item(item_id: int, body: ItemPatch, owner: str = Depends(auth)):
    with db.session() as c:
        row = c.execute("SELECT ci.*, p.finishes FROM collection_items ci JOIN printings p ON p.id=ci.printing_id "
                        "WHERE ci.id=? AND ci.owner_id=?", (item_id, owner)).fetchone()
        if not row:
            raise HTTPException(404)
        qty = body.qty if body.qty is not None else row["qty"]
        fin = body.finish or row["finish"]
        if fin not in db.jloads(row["finishes"], []):
            raise HTTPException(400, f"No {fin!r} finish for this printing")
        if qty < 1:
            c.execute("DELETE FROM collection_items WHERE id=?", (item_id,))
            return {"deleted": True}
        try:
            c.execute("UPDATE collection_items SET qty=?, condition=?, finish=? WHERE id=?",
                      (qty, body.condition or row["condition"], fin, item_id))
        except Exception:
            raise HTTPException(409, "An entry with that finish/condition already exists; edit its quantity instead.")
    return {"ok": True}


@app.delete("/api/collection/{item_id}")
def delete_item(item_id: int, owner: str = Depends(auth)):
    with db.session() as c:
        n = c.execute("DELETE FROM collection_items WHERE id=? AND owner_id=?", (item_id, owner)).rowcount
    if not n:
        raise HTTPException(404)
    return {"ok": True}


@app.get("/api/collection/export.csv")
def export_csv(owner: str = Depends(auth)):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Quantity", "Name", "Set", "Set Name", "Collector Number", "Finish", "Condition", "Language", "Unit Price USD"])
    for i in collection(owner=owner):
        w.writerow([i["qty"], i["name"], i["set_code"], i["set_name"], i["collector_number"], i["finish"],
                    i["condition"], i["language"], i["unit_price"] if i["unit_price"] is not None else ""])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=collection.csv"})


# ------------------------------------------------------------------ static
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


config.ensure_dirs()
app.mount("/images", StaticFiles(directory=config.IMAGES_DIR), name="images")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
