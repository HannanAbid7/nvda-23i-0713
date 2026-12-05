from fastapi.testclient import TestClient

from nvda.api.app import Components, create_app
from nvda.config import load_settings


def _client(offline_env, built):
    def build(s):
        built.append(s)
        return Components(settings=s)
    return TestClient(create_app(load_settings(offline_env), build=build, start_agent=False))


def test_home_shows_connect_popup_in_offline_mode(offline_env):
    with _client(offline_env, []) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Connect to the market API" in r.text
        assert 'display:flex' in r.text


def test_connect_switches_to_replay_and_persists(offline_env):
    built = []
    with _client(offline_env, built) as c:
        r = c.post("/connect", json={"market_api_url": "https://market.example/", "market_api_token": "t0k",
                                     "session_id": "s-1"})
        assert r.status_code == 200 and r.json()["mode"] == "replay"
        assert built[-1].is_replay and built[-1].market_api_url == "https://market.example"
        assert "t0k" not in r.text and "t0k" not in c.get("/connection").text
    with _client(offline_env, built):           # restart picks up the saved connection
        assert built[-1].is_replay and built[-1].session_id == "s-1"


def test_connect_rejects_bad_input(offline_env):
    with _client(offline_env, []) as c:
        assert c.post("/connect", json={"market_api_url": "https://x/v1", "market_api_token": "t",
                                        "session_id": "s"}).status_code == 422
        assert c.post("/connect", json={"market_api_url": "", "market_api_token": "t",
                                        "session_id": "s"}).status_code == 422
