"""The client keeps an answer going when routers die, freeze or refuse."""
import signal, subprocess, sys, time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_engine import PROMPT, ROOT, engine, make_model, pytestmark  # noqa: F401
from test_router import needs_go
from test_server import server  # noqa: F401

sys.path.insert(0, str(ROOT / "router"))
from client import Refused, stream

JOB = dict(prompt=PROMPT, max_tokens=600)


class Routers:
    def __init__(self, binary, worker):
        self.binary, self.worker, self.all = str(binary), worker, []

    def start(self, listen="127.0.0.1:0"):
        p = subprocess.Popen([self.binary, "--workers", self.worker, "--listen", listen], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True)
        self.all.append(p)
        return p, p.stdout.readline().split()[-1]


@pytest.fixture
def routers(server, tmp_path):
    binary = tmp_path / "router"
    subprocess.run(["go", "build", "-o", str(binary), "."], cwd=ROOT / "router", check=True)
    r = Routers(binary, server)
    yield r
    for p in r.all:
        p.kill()


@pytest.fixture(scope="module")
def want(server):
    return list(stream(server, JOB))


def crash_after(n, urls, action, retries, **options):
    got = []
    for token in stream(urls, JOB, on_retry=lambda why, at: retries.append(at), **options):
        got.append(token)
        if len(got) == n:
            action()
    return got


@needs_go
def test_a_router_that_comes_back(routers, want):
    p, url = routers.start()

    def restart():
        p.kill()
        p.wait()
        routers.start(url.removeprefix("http://"))

    retries = []
    assert crash_after(100, url, restart, retries) == want and retries


@needs_go
def test_another_router_takes_over(routers, want):
    (p, a), (_, b) = routers.start(), routers.start()
    retries = []
    assert crash_after(100, [a, b], p.kill, retries) == want and retries


@needs_go
def test_a_frozen_router(routers, want):
    (p, a), (_, b) = routers.start(), routers.start()
    retries, start = [], time.time()
    assert crash_after(100, [a, b], lambda: p.send_signal(signal.SIGSTOP), retries, silence=2) == want and retries
    assert 1.5 < time.time() - start < 10


def test_a_wrong_request_is_not_repeated(server):
    retries = []
    with pytest.raises(Refused, match="empty"):
        list(stream(server, dict(prompt=[], max_tokens=5), on_retry=lambda *a: retries.append(a)))
    assert not retries


def test_gives_up(server):
    start = time.time()
    with pytest.raises(ConnectionError, match="gave up"):
        list(stream("http://127.0.0.1:1", JOB, patience=1))
    assert 1 <= time.time() - start < 5
