from fastapi.testclient import TestClient
from src.deploy.app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_count_rejects_non_image():
    r = client.post("/count", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
