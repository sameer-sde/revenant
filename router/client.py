"""
A client that survives a crash of the router.

The router keeps nothing that would have to survive. The client has the prompt and
every token it received, and recovery is exact, so it can ask any router to go on from
there and get the same answer. A router that wakes up late cannot do harm: nobody
listens to the old connection any more.
"""
import http.client, json, time, urllib.error, urllib.request, uuid


class Refused(Exception):
    """The request itself is wrong, or was given up on. Asking again would not help."""


def stream(urls, job, silence=5, patience=30, on_retry=None):
    """
    Yield the tokens of one answer. `urls` is one router's address, or several.

    Asks again if the connection is lost or shows no sign of life for `silence`
    seconds. Gives up after `patience` seconds without one from anybody.
    """
    urls = [urls] if isinstance(urls, str) else list(urls)
    tokens = list(job.get("delivered", []))
    # The key stays the same, so that copies of the cache are found again.
    job = {"key": uuid.uuid4().hex} | job
    attempt, last_sign = 0, time.monotonic()
    while True:
        body = json.dumps(job | {"delivered": tokens}).encode()
        request = urllib.request.Request(urls[attempt % len(urls)] + "/generate", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=silence) as r:
                for text in r:
                    if not text.endswith(b"\n"):
                        break  # half a line: the router died while sending it
                    line = json.loads(text)
                    last_sign = time.monotonic()
                    if "error" in line:
                        raise Refused(line["error"])
                    if "token" in line:
                        tokens.append(line["token"])
                        yield line["token"]
                        if line.get("done"):
                            return
            problem = "the connection ended early"
        except urllib.error.HTTPError as e:
            message = e.read().decode(errors="replace").strip()
            if e.code != 503:
                raise Refused(message) from None
            problem = message
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            problem = str(e) or type(e).__name__
        if time.monotonic() - last_sign > patience:
            raise ConnectionError(f"gave up after {patience} s: {problem}")
        attempt += 1
        if on_retry:
            on_retry(problem, len(tokens))
        time.sleep(0.2)
