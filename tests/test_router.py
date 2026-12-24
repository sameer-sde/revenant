"""Tests the router: alone with fake workers, and with real ones that get killed."""
import json, shutil, subprocess, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_engine import ROOT, engine, make_model, pytestmark  # noqa: F401

needs_go = pytest.mark.skipif(not shutil.which("go"), reason="needs Go")


@needs_go
def test_with_fake_workers():
    r = subprocess.run(["go", "test", "-race", "./..."], cwd=ROOT / "router", capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@needs_go
def test_the_simulation_notices_planted_bugs():
    r = subprocess.run([sys.executable, str(ROOT / "router/plant_bugs.py"), "--seeds", "120"], capture_output=True, text=True)
    # Two of the bugs are too rare for a short run, so this only checks the others.
    rows = {line[:40].strip(): int(line[40:].split()[0]) for line in r.stdout.splitlines() if " of 120" in line}
    assert rows.pop("none") == 0, r.stdout + r.stderr
    rare = {"the old worker is still heard", "copies of another question are used"}
    assert len(rows) == 6 and all(n for name, n in rows.items() if name not in rare), r.stdout + r.stderr


@needs_go
def test_killing_real_workers(engine, tmp_path):
    router = tmp_path / "router"
    subprocess.run(["go", "build", "-o", str(router), "."], cwd=ROOT / "router", check=True)
    make_model(tmp_path, False)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([[(11 * i + 5 * j) % 200 for j in range(5 + i)] for i in range(12)]))
    r = subprocess.run([sys.executable, str(ROOT / "router/crash_test.py"), "--model", str(tmp_path), "--jobs", str(jobs),
                        "--server", str(engine.parent / "revenant_server"), "--router", str(router), "--dtype", "float32",
                        "--max-tokens", "800", "--rounds", "2", "--silence", "2", "--freeze", "3"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
