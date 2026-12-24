"""Cache copies between workers: any copy may be lost, late or wrong, but no answer may change."""
import http.server, json, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_engine import PROMPT, engine, make_model, pytestmark  # noqa: F401
from test_server import ask, health, post, server, wait_for  # noqa: F401

LONG = 150


class Standby(http.server.BaseHTTPRequestHandler):
    """Keeps every copy it is sent, exactly as it came."""

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.got.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_):
        pass


@pytest.fixture(scope="module")
def recorded(server):
    """The full answer, and the copies made while it was written."""
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Standby)
    s.got = []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    full = ask(server, prompt=PROMPT, max_tokens=LONG, key="a", backup=f"http://127.0.0.1:{s.server_port}")
    end = time.time() + 10
    while not any(path == "/copy/drop" for path, _ in s.got) and time.time() < end:
        time.sleep(0.02)
    s.shutdown()
    assert s.got[-1][0] == "/copy/drop" and json.loads(s.got[-1][1]) == {"key": "a", "after": 0}
    return full, [body for path, body in s.got if path == "/copy"]


def send(url, body):
    return urllib.request.urlopen(urllib.request.Request(
        url + "/copy", body, {"Content-Type": "application/octet-stream"}), timeout=10).status


def rekey(body, key, **changes):
    """The same copy for another request, or with something wrong in it."""
    head, raw = body.split(b"\n", 1)
    return json.dumps(json.loads(head) | {"key": key} | changes).encode() + b"\n" + raw


def recover(url, full, k, key):
    """Continue after k tokens. Returns how many tokens came from copies."""
    before = health(url)["restored"]
    assert ask(url, prompt=PROMPT, max_tokens=LONG, delivered=full[:k], key=key) == full[k:]
    assert health(url)["copy_bytes"] == 0, "used copies should be forgotten"
    return health(url)["restored"] - before


def test_only_new_entries_are_sent(recorded):
    full, copies = recorded
    heads = [json.loads(c.split(b"\n", 1)[0]) for c in copies]
    assert [h["from"] for h in heads] == [0, 32, 64, 96]
    assert sum((h["tokens"] for h in heads), []) == full[:128]
    assert len({len(c.split(b"\n", 1)[1]) for c in copies}) == 1, "a copy should not grow with the answer"


@pytest.mark.parametrize("name,k,which,want", [
    ("all", 140, [0, 1, 2, 3], 128),
    ("out-of-order", 140, [3, 1, 0, 2], 128),
    ("twice", 140, [0, 0, 1, 1], 64),
    ("last-one-lost", 140, [0, 1, 2], 96),
    ("gap", 140, [0, 2, 3], 32),
    ("first-one-lost", 140, [1, 2, 3], 0),
    ("none", 140, [], 0),
    ("ahead-of-the-user", 50, [0, 1, 2, 3], 49),
    ("ahead-by-one", 32, [0], 31),
    ("exactly-full", 33, [0], 32),
    ("first-token", 1, [0], 0),
])
def test_uses_what_it_can(server, recorded, name, k, which, want):
    full, copies = recorded
    for i in which:
        assert send(server, rekey(copies[i], name)) == 200
    assert recover(server, full, k, name) == want


def test_copies_of_another_answer_are_not_used(server, recorded):
    full, copies = recorded
    head = json.loads(copies[1].split(b"\n", 1)[0])
    wrong = head["tokens"][:10] + [(head["tokens"][10] + 1) % 200] + head["tokens"][11:]
    send(server, rekey(copies[0], "w"))
    send(server, rekey(copies[1], "w", tokens=wrong))
    assert recover(server, full, 140, "w") == 32


def test_copies_of_another_question_are_not_used(server, recorded):
    """Found by the simulation: two users with the same key, whose answers begin the same way."""
    full, copies = recorded
    job = dict(prompt=[5, 6, 7], max_tokens=LONG, delivered=full[:140])
    want = ask(server, **job)
    for i in range(4):
        send(server, rekey(copies[i], "q"))
    before = health(server)["restored"]
    assert ask(server, **job, key="q") == want
    assert health(server)["restored"] == before


def test_damaged_copies_are_refused(server, recorded):
    full, copies = recorded
    good = rekey(copies[0], "d")
    flipped = bytearray(good)
    flipped[-1000] ^= 1
    for bad in (bytes(flipped), good[:-4], good + b"1234", b"no header", b"{}\n", b"",
                rekey(copies[0], "d", **{"from": -1}), rekey(copies[0], "d", tokens=[]), rekey(copies[0], None)):
        with pytest.raises(urllib.error.HTTPError) as e:
            send(server, bad)
        assert e.value.code == 400
    assert recover(server, full, 140, "d") == 0


def test_copies_wait_for_a_user_who_was_cut_off(server, recorded):
    full, copies = recorded
    for i in range(4):
        send(server, rekey(copies[i], "c"))

    def have():
        return json.load(urllib.request.urlopen(server + "/copy?key=c", timeout=10))["tokens"]

    def drop(after):
        urllib.request.urlopen(urllib.request.Request(server + "/copy/drop", json.dumps(dict(key="c", after=after)).encode(),
                                                      {"Content-Type": "application/json"}), timeout=10)

    assert have() == 128
    drop(1)
    assert have() == 128, "a new router may still ask for them"
    time.sleep(1.2)
    assert have() == 0 and health(server)["copy_bytes"] == 0
    send(server, rekey(copies[0], "c"))
    drop(5)
    assert recover(server, full, 140, "c") == 32


def test_a_missing_standby_does_not_matter(server, recorded):
    full, _ = recorded
    assert ask(server, prompt=PROMPT, max_tokens=LONG, key="m", backup="http://127.0.0.1:1") == full


def test_a_standby_that_never_answers_does_not_slow_the_engine(server, recorded):
    import socket
    full, _ = recorded
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        start = time.time()
        assert ask(server, prompt=PROMPT, max_tokens=LONG, key="n", backup=f"http://127.0.0.1:{s.getsockname()[1]}") == full
        assert time.time() - start < 2, "the standby times out after 2 seconds, and nobody should wait for that"
