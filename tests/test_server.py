"""Runs the HTTP server on a tiny random model and treats it badly."""
import json, socket, subprocess, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_engine import PROMPT, engine, make_model, pytestmark, run_engine  # noqa: F401


def start(engine, folder, *flags):
    p = subprocess.Popen([str(engine.parent / "revenant_server"), "--model", str(folder), "--port", "0",
                          "--dtype", "float32", *flags], stdout=subprocess.PIPE, text=True)
    return p, p.stdout.readline().split()[-1]


@pytest.fixture(scope="module")
def server(engine, tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    make_model(folder, False)
    p, url = start(engine, folder)
    yield url
    alive = p.poll() is None
    p.kill()
    assert alive, "the server should survive every test"


def post(url, **body):
    return urllib.request.urlopen(urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                                         {"Content-Type": "application/json"}), timeout=60)


def ask(url, **body):
    lines = [x for x in map(json.loads, post(url, **body)) if "token" in x]
    assert [x.get("done", False) for x in lines] == [False] * (len(lines) - 1) + [True]
    return [x["token"] for x in lines]


def health(url):
    return json.load(urllib.request.urlopen(url + "/health", timeout=10))


def wait_for(url, seconds=10, **want):
    end = time.time() + seconds
    while time.time() < end:
        now = health(url)
        if all(now[k] == v for k, v in want.items()):
            return
        time.sleep(0.02)
    raise AssertionError(f"wanted {want}, got {now}")


def test_same_answer_as_the_command_line(engine, server, tmp_path):
    make_model(tmp_path, False)
    want = run_engine(engine, tmp_path, PROMPT, 40, set(), "float32")[0]
    assert ask(server, prompt=PROMPT, max_tokens=40) == want


def test_many_users_at_once(server):
    prompts = [[(7 * i + 3 * j) % 200 for j in range(3 + i % 5)] for i in range(40)]
    alone = [ask(server, prompt=p, max_tokens=30) for p in prompts[:8]]
    with ThreadPoolExecutor(40) as pool:
        got = list(pool.map(lambda p: ask(server, prompt=p, max_tokens=30), prompts))
    assert got[:8] == alone and all(len(x) == 30 for x in got)


def test_continues_an_answer_from_another_server(server):
    full = ask(server, prompt=PROMPT, max_tokens=40)
    for k in (1, 17, 39):
        assert ask(server, prompt=PROMPT, max_tokens=40, delivered=full[:k]) == full[k:]


def test_signs_of_life_while_waiting(server):
    stay = [post(server, prompt=PROMPT, max_tokens=4000) for _ in range(15)]
    wait_for(server, running=15)
    line = json.loads(post(server, prompt=PROMPT, max_tokens=5).readline())
    assert "token" in line or line["step"] > 0
    for r in stay:
        r.close()
    wait_for(server, running=0)


def test_a_long_prompt(server):
    assert len(ask(server, prompt=[150] * 3500, max_tokens=5)) == 5


def test_stop_token(server):
    full = ask(server, prompt=PROMPT, max_tokens=40)
    assert ask(server, prompt=PROMPT, max_tokens=40, stop=[full[9]]) == full[:full.index(full[9]) + 1]


def test_leaving_frees_the_row(server):
    r = post(server, prompt=PROMPT, max_tokens=4000)
    r.readline()
    assert health(server)["running"] == 1
    r.close()
    wait_for(server, running=0)


def test_leaving_the_queue(server):
    stay = [post(server, prompt=PROMPT, max_tokens=4000) for _ in range(15)]
    wait_for(server, running=15)
    # Raw sockets, because urllib would wait here for the first token.
    body = json.dumps(dict(prompt=PROMPT, max_tokens=4000)).encode()
    host, port = server.removeprefix("http://").split(":")
    queued = [socket.create_connection((host, int(port))) for _ in range(5)]
    for s in queued:
        s.sendall(b"POST /generate HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    wait_for(server, waiting=5)
    for s in queued:
        s.close()
    wait_for(server, waiting=0, running=15)
    for r in stay:
        r.close()
    wait_for(server, running=0)


def test_a_reader_who_stops_does_not_block_others(server):
    stuck = post(server, prompt=PROMPT, max_tokens=4000)  # never read
    start = time.time()
    assert len(ask(server, prompt=PROMPT, max_tokens=50)) == 50
    assert time.time() - start < 20
    stuck.close()
    wait_for(server, running=0)


@pytest.mark.parametrize("body,message", [
    (dict(prompt=[]), "empty"),
    (dict(max_tokens=5), "prompt"),
    (dict(prompt=[200]), "out of range"),
    (dict(prompt=[-1]), "out of range"),
    (dict(prompt=[1], max_tokens=0), "positive"),
    (dict(prompt=[1] * 100, max_tokens=4000), "at most"),
    (dict(prompt=[1], max_tokens=2, delivered=[3, 4]), "already"),
    (dict(prompt=[1], delivered=[3], stop=[3]), "stop token"),
    *[(dict(prompt=[1, 2, 3], stop=[1], delivered=[2]) | {field: wrong}, "type")
      for field in ("prompt", "max_tokens", "stop", "delivered") for wrong in (None, "hello", {"a": 1}, ["b"])],
])
def test_bad_requests(server, body, message):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(server, **body)
    assert e.value.code == 400 and message in json.load(e.value)["error"]


def test_memory_limit(engine, server, tmp_path):
    make_model(tmp_path, False)
    p, url = start(engine, tmp_path, "--memory-gb", "0.012")
    try:
        big = dict(prompt=[7] * 900, max_tokens=100)
        with pytest.raises(urllib.error.HTTPError) as e:
            post(url, prompt=[7] * 3000, max_tokens=100)
        assert e.value.code == 400 and json.load(e.value)["error"].startswith("too long: 3000 prompt tokens")
        jobs = [dict(prompt=PROMPT, max_tokens=100 + 20 * i) for i in range(10)] + [big]
        with ThreadPoolExecutor(20) as pool:
            got = list(pool.map(lambda job: ask(url, **job), jobs))
        assert got == [ask(server, **job) for job in jobs]
        wait_for(url, running=0, waiting=0)
        assert health(url)["cache_bytes"] < 1e6, "memory should be free again"
    finally:
        p.kill()


def test_small_batches_for_measuring(engine, server, tmp_path):
    make_model(tmp_path, False)
    p, url = start(engine, tmp_path, "--min-rows", "1")
    try:
        assert ask(url, prompt=PROMPT, max_tokens=40) == ask(server, prompt=PROMPT, max_tokens=40)
        wait_for(url, running=0, rows=1)
    finally:
        p.kill()


def test_the_port_is_not_shared(engine, server, tmp_path):
    make_model(tmp_path, False)
    r = subprocess.run([str(engine.parent / "revenant_server"), "--model", str(tmp_path), "--port",
                        server.split(":")[-1]], capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and "in use" in r.stderr


def test_not_json(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(server + "/generate", b"{oops")
    assert e.value.code == 400
