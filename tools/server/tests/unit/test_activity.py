# fork tests: GET /activity, who uses the server now. See PLAN-busy-indicator.md

import json
import threading
import time
from contextlib import contextmanager
from urllib.parse import quote

import pytest
import requests
from utils import *

server = ServerPreset.tinyllama2()

SECRET_PROMPT = "zebra umbrella"
CONV_ID = "conv-that-nobody-may-see"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.enable_ctx_shift = True  # a request can write until its client leaves
    yield


def activity(headers=None):
    res = server.make_request("GET", "/activity", headers=headers)
    assert res.status_code == 200
    return res.body


def wait_for(check, timeout=10.0):
    t_end = time.time() + timeout
    while True:
        data = activity()
        if check(data):
            return data
        assert time.time() < t_end, f"timeout, last answer: {json.dumps(data)}"
        time.sleep(0.02)


def is_idle(data):
    return not data["busy"] and data["requests"] == []


def states(data):
    return [r["state"] for r in data["requests"]]


def chat_body(n_predict, **extra):
    return {
        "messages": [{"role": "user", "content": SECRET_PROMPT}],
        "max_tokens": n_predict,
        "ignore_eos": True,
        "stream": True,
        **extra,
    }


@contextmanager
def endless_chat(headers=None):
    """A chat that writes until the block ends. Yields its completion id."""
    with requests.post(server.make_url("/v1/chat/completions"), json=chat_body(1000000), headers=headers, stream=True) as res:
        assert res.status_code == 200
        lines = (ln for ln in res.iter_lines() if ln.startswith(b"data: "))
        cmpl_id = json.loads(next(lines)[6:])["id"]
        # a client that does not read holds the writer, not the slot
        stop = threading.Event()

        def drain():
            try:
                while not stop.is_set() and next(lines, None) is not None:
                    pass
            except Exception:
                pass

        thread = threading.Thread(target=drain, daemon=True)
        thread.start()
        yield cmpl_id
        stop.set()
        thread.join(5)


def test_idle_then_last():
    server.start()
    data = activity()
    assert data == {"busy": False, "slots": 1, "requests": [], "lease": None, "last": None}

    res = server.make_request("POST", "/completion", data={"prompt": "Hi", "n_predict": 2}, headers={"X-Client-Name": "Butler"})
    assert res.status_code == 200
    data = wait_for(is_idle)
    assert data["last"]["client"] == "Butler"
    assert data["last"]["kind"] == "completion"
    assert data["last"]["mine"] is False
    assert data["last"]["ended_ms_ago"] >= 0


def test_running_and_waiting():
    server.start()
    with endless_chat({"X-Client-Name": "Butler", "X-Client-Id": "id-butler"}):
        data = wait_for(lambda d: states(d) == ["writing"])
        first = data["requests"][0]
        assert data["busy"] is True
        assert first["client"] == "Butler"
        assert first["kind"] == "chat"
        assert first["prompt"]["total"] > 0
        assert first["prompt"]["done"] == first["prompt"]["total"]
        assert first["max"] == 1000000
        assert "ahead" not in first
        wait_for(lambda d: d["requests"][0]["generated"] > first["generated"])

        results = []
        waiter = threading.Thread(target=lambda: results.append(server.make_request(
            "POST", "/completion", data={"prompt": "Hi", "n_predict": 2}, headers={"X-Client-Name": "Scribe", "X-Client-Id": "id-scribe"})))
        waiter.start()
        data = wait_for(lambda d: states(d) == ["writing", "waiting"])
        assert data["requests"][1]["client"] == "Scribe"
        assert data["requests"][1]["ahead"] == 1

        # each client sees its own request as its own
        assert [r["mine"] for r in activity({"X-Client-Id": "id-scribe"})["requests"]] == [False, True]
        assert [r["mine"] for r in activity({"X-Client-Id": "id-butler"})["requests"]] == [True, False]
        assert [r["mine"] for r in activity()["requests"]] == [False, False]

    waiter.join(10)
    assert results[0].status_code == 200
    data = wait_for(is_idle)
    assert data["last"]["client"] == "Scribe"
    assert activity({"X-Client-Id": "id-scribe"})["last"]["mine"] is True


def test_waiting_client_that_leaves():
    server.start()
    with endless_chat():
        wait_for(lambda d: states(d) == ["writing"])
        with pytest.raises(requests.exceptions.ReadTimeout):
            server.make_request("POST", "/completion", data={"prompt": "Hi", "n_predict": 2}, timeout=0.5)
        wait_for(lambda d: states(d) == ["writing"])
    wait_for(is_idle)


def test_paused():
    server.start()
    with endless_chat() as cmpl_id:
        wait_for(lambda d: states(d) == ["writing"])
        for action, state in (("pause", "paused"), ("resume", "writing")):
            res = server.make_request("POST", "/v1/chat/completions/control", data={"id": cmpl_id, "action": action})
            assert res.status_code == 200
            wait_for(lambda d: states(d) == [state])


def test_many_slots_one_entry():
    server.n_slots = 2
    server.start()
    body = {"prompt": "Hi", "n_predict": 1000000, "ignore_eos": True, "stream": True, "n": 2}
    with requests.post(server.make_url("/v1/completions"), json=body, stream=True) as res:
        assert res.status_code == 200
        data = wait_for(lambda d: states(d) == ["writing"])
        assert data["slots"] == 2
        assert data["requests"][0]["max"] == 2000000
    wait_for(is_idle)


def test_refused_request_is_not_last():
    server.start()
    res = server.make_request("POST", "/completion", data={"n_predict": 2})
    assert res.status_code == 400
    data = wait_for(is_idle)
    assert data["last"] is None


def test_lease():
    server.start()
    res = server.make_request("POST", "/gpu/lease", data={"bytes": 1024 * 1024, "ttl_ms": 60000, "holder": "wisp-asr"})
    assert res.status_code == 200
    lease_id = res.body["lease"]
    data = wait_for(lambda d: d["lease"] is not None)
    assert data["busy"] is True
    assert data["lease"]["holder"] == "wisp-asr"
    assert 0 < data["lease"]["expires_in_ms"] <= 60000
    assert lease_id not in json.dumps(data)  # the id is what releases it

    assert server.make_request("DELETE", f"/gpu/lease/{lease_id}").status_code == 200
    wait_for(is_idle)

    # one that is never released
    res = server.make_request("POST", "/gpu/lease", data={"bytes": 1024 * 1024, "ttl_ms": 1000, "holder": "crashed"})
    assert res.status_code == 200
    wait_for(lambda d: d["lease"] is not None)
    wait_for(is_idle)


def test_nothing_private():
    server.start()
    headers = {"X-Client-Id": "id-secret", "X-Conversation-Id": CONV_ID}
    try:
        with endless_chat(headers):
            data = wait_for(lambda d: states(d) == ["writing"])
            text = json.dumps([data, activity({"X-Client-Id": "id-secret"})])
            for secret in (SECRET_PROMPT, CONV_ID, "id-secret"):
                assert secret not in text
        # a resumable stream goes on without its client, and stays in the list
        assert states(activity()) == ["writing"]
    finally:
        requests.delete(server.make_url(f"/v1/stream?conv_id={CONV_ID}"))
    wait_for(is_idle)


@pytest.mark.parametrize("headers, name", [
    ({"X-Client-Name": quote("K\u00fcche \u2615")}, "K\u00fcche \u2615"),
    ({"X-Client-Name": "%20%20Butler%0A%1b[31m%20"}, "Butler[31m"),
    ({"X-Client-Name": quote("\u00e9" * 100)}, "\u00e9" * 64),
    ({"X-Client-Name": "50% off"}, "50% off"),
    ({"X-Client-Name": "%20", "User-Agent": "curl/8.5.0"}, "curl"),
    ({"User-Agent": "python-httpx/0.27.0"}, "Python program"),
    ({"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15"}, "iPhone browser"),
    ({"User-Agent": "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36"}, "Android browser"),
    ({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}, "Windows browser"),
])
@pytest.mark.reuse_server
def test_names(headers, name):
    server.start()
    res = server.make_request("POST", "/completion", data={"prompt": "Hi", "n_predict": 1}, headers=headers)
    assert res.status_code == 200
    assert wait_for(is_idle)["last"]["client"] == name


def test_needs_api_key():
    server.api_key = "sk-test"
    server.start()
    assert server.make_request("GET", "/activity").status_code == 401
    assert server.make_request("GET", "/activity", headers={"Authorization": "Bearer sk-test"}).status_code == 200


def test_does_not_wake_the_server():
    server.sleep_idle_seconds = 1
    server.start()

    def is_sleeping():
        return server.make_request("GET", "/props").body["is_sleeping"]

    # asked all the time, and it still goes to sleep
    t_end = time.time() + 10
    while not is_sleeping():
        assert time.time() < t_end
        activity()
        time.sleep(0.1)
    for _ in range(5):
        assert is_idle(activity())
    assert is_sleeping()


def test_embedding():
    server.server_embeddings = True
    server.start()
    res = server.make_request("POST", "/embeddings", data={"input": ["Hi", "there"]}, headers={"X-Client-Name": "Search"})
    assert res.status_code == 200
    last = wait_for(is_idle)["last"]
    assert (last["client"], last["kind"]) == ("Search", "embedding")
