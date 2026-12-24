"""
Would the simulation notice a bug? Plants some on purpose and counts.

    python router/plant_bugs.py              500 seeds for each bug
    python router/plant_bugs.py --seeds 5000

Bugs in the router are made by changing its real code in a temporary copy. Bugs in the
handling of cache copies are made in the simulated workers.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# name, what is changed in router.go, bug in the simulated workers
BUGS = [
    ("none", [], ""),
    ("the old worker is still heard", [
        ("\tctx, cancel := context.WithCancel(ctx)\n\tdefer cancel()\n\tlines := make(chan line)\n",
         "\tshared, _ := heard.LoadOrStore(ctx, make(chan line))\n\tlines := shared.(chan line)\n"),
        ("type line struct {", "var heard sync.Map\n\ntype line struct {")], ""),
    ("one entry of a cache copy is wrong", [], "wrong copy"),
    ("a word is lost in the move", [
        ("\t\t\taccepted = append(accepted, token)\n",
         "\t\t\taccepted = append(accepted, token)\n\t\t\tif attempt > 1 && len(accepted) == len(job.Delivered)+1 {\n\t\t\t\treturn nil\n\t\t\t}\n")], ""),
    ("a word is sent twice in the move", [
        ("\t\tjob.Delivered = accepted\n", "\t\tjob.Delivered = accepted[:max(0, len(accepted)-1)]\n")], ""),
    ("copies of another question are used", [], "another question"),
    ("a silent worker is never given up on", [
        ("\t\tcase <-silence.C:\n\t\t\treturn errSilent\n", "\t\tcase <-silence.C:\n")], ""),
]


def run(changes, plant, seeds):
    with tempfile.TemporaryDirectory() as folder:
        for f in [*HERE.glob("*.go"), HERE / "go.mod"]:
            shutil.copy(f, folder)
        code = (Path(folder) / "router.go").read_text()
        for old, new in changes:
            if code.count(old) != 1:
                raise SystemExit(f"router.go has changed, this no longer fits:\n{old}")
            code = code.replace(old, new)
        (Path(folder) / "router.go").write_text(code)
        r = subprocess.run(["go", "test", "-count=1", "-timeout=60m", "-run", "TestSimulation$", "-v", "."], cwd=folder, text=True,
                           capture_output=True, env=os.environ | {"SIM_SEEDS": str(seeds), "SIM_PLANT": plant})
    found = re.search(r"failing seeds: (\d+)", r.stdout)
    if not found:
        raise SystemExit(r.stdout[-3000:] + r.stderr[-3000:])
    kinds = re.findall(r"^  (.+?), in (\d+) seeds\.", r.stdout, re.M)
    return int(found[1]), sorted(kinds, key=lambda k: -int(k[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=500)
    args = ap.parse_args()
    print(f"{'planted bug':<40}{'failing seeds':>15}   what was noticed")
    ok = True
    for name, changes, plant in BUGS:
        failed, kinds = run(changes, plant, args.seeds)
        print(f"{name:<40}{f'{failed} of {args.seeds}':>15}   " + (", ".join(f"{k} ({n})" for k, n in kinds) or "nothing"), flush=True)
        ok = ok and (failed == 0 if name == "none" else failed > 0)
    print("\nNo false alarm, and every bug was caught." if ok else "\nNOT as expected.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
