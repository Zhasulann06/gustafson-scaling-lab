"""Run each task in order, optionally committing its telemetry immediately."""

import argparse
import subprocess
import sys
from pathlib import Path

from bench import ROOT

TASKS = (
    "task1_mc.py",
    "task2_membw.py",
    "task3_serial_dom.py",
    "task4_nbody_weak.py",
)


def commit(path, message):
    subprocess.run(["git", "add", "--", str(path)], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "-m", message, "--", str(path)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--commit", action="store_true")
    parser.add_argument("--logs", type=Path, default=ROOT / "logs")
    parser.add_argument("--results", type=Path, default=ROOT / "RESULTS.txt")
    args = parser.parse_args()
    logs = args.logs.resolve()
    results = args.results.resolve()
    if args.commit and not (logs.is_relative_to(ROOT) and results.is_relative_to(ROOT)):
        parser.error("--commit requires repository-local paths")
    profile = ["--quick"] if args.quick else []
    for number, task in enumerate(TASKS, 1):
        subprocess.run([sys.executable, str(ROOT / task), "--output", str(logs), *profile],
                       cwd=ROOT, check=True)
        if args.commit:
            commit(logs / f"task{number}.jsonl", f"Record task {number} benchmark telemetry")

    results.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([sys.executable, str(ROOT / "verify_gustafson.py"),
                           "--logs", str(logs), *profile], cwd=ROOT, stdout=subprocess.PIPE) as verify:
        with results.open("wb") as output:
            for line in verify.stdout:
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
                output.write(line)
        status = verify.wait()
        if status:
            return status
    if args.commit:
        commit(results, "Capture Gustafson verification output")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
