from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_pages():
    assert client.get("/health").json() == {"status": "ok"}
    for path in ["/", "/overview", "/dataset", "/architecture", "/performance", "/history"]:
        response = client.get(path)
        assert response.status_code == 200, path
        assert 'id="theme"' in response.text


def test_upload_validation():
    bad = client.post("/api/v1/track", files={"files": ("a.txt", b"x")})
    assert bad.status_code == 400
    assert client.get("/api/v1/jobs/unknown").status_code == 404


def test_path_traversal_is_refused():
    assert client.get("/plots/..%2F..%2Fsecret.png").status_code == 404
