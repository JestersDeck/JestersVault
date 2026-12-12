import cv2, numpy as np, pytest
from fastapi.testclient import TestClient
from jestersvault.server.app import app
from jestersvault.vision.detect import CANON_H, CANON_W
from jestersvault.vision.synth import simulate_photo
from conftest import fake_card


@pytest.fixture()
def client(catalogue):
    with TestClient(app) as c:
        yield c


def photo_bytes(i, seed=0):
    r = cv2.resize(fake_card(i), (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", simulate_photo(r, np.random.default_rng(seed)))[1].tobytes()


def upload(client, i, **kw):
    return client.post("/api/scans", files={"file": ("p.jpg", photo_bytes(i), "image/jpeg")},
                       data={"game": "mtg", "device": "phone"}, **kw)


def test_scan_goes_to_inbox_not_collection(client):
    s = upload(client, 4).json()
    assert s["status"] == "pending" and s["result"]["candidates"][0]["id"] == "mtg:fake-004"
    assert client.get("/api/collection").json() == []          # nothing committed yet
    assert any(x["id"] == s["id"] for x in client.get("/api/scans").json())


def test_commit_flow_merges_quantities_and_validates(client):
    a, b = upload(client, 6, ), upload(client, 6, )
    pid = "mtg:fake-006"
    assert client.post(f"/api/scans/{a.json()['id']}/commit", json={"printing_id": pid, "finish": "etched"}).status_code == 400
    assert client.post(f"/api/scans/{a.json()['id']}/commit", json={"printing_id": pid, "finish": "foil"}).status_code == 200
    assert client.post(f"/api/scans/{a.json()['id']}/commit", json={"printing_id": pid, "finish": "foil"}).status_code == 409
    client.post(f"/api/scans/{b.json()['id']}/commit", json={"printing_id": pid, "finish": "foil", "qty": 2})
    items = [i for i in client.get("/api/collection").json() if i["printing_id"] == pid]
    assert len(items) == 1 and items[0]["qty"] == 3 and items[0]["unit_price"] == 4.0


def test_reject_and_bad_upload(client):
    s = upload(client, 8).json()
    assert client.post(f"/api/scans/{s['id']}/reject").status_code == 200
    assert all(x["id"] != s["id"] for x in client.get("/api/scans").json())
    assert client.post("/api/scans", files={"file": ("x.jpg", b"not an image", "image/jpeg")},
                       data={"game": "mtg"}).status_code == 400


def test_non_local_clients_need_the_pairing_token(catalogue):
    from jestersvault import config
    with TestClient(app, client=("192.168.1.50", 5000)) as c:
        assert c.get("/api/scans").status_code == 401
        assert c.get("/api/scans", headers={"X-Token": "nope"}).status_code == 401
        assert c.get("/api/scans", headers={"X-Token": config.get_token()}).status_code == 200


def test_search_and_stats_and_csv(client):
    assert client.get("/api/printings/search", params={"q": "fake card 1"}).json()
    assert client.get("/api/collection/stats").json()["cards"] >= 0
    assert client.get("/api/collection/export.csv").text.startswith("Quantity,Name")
