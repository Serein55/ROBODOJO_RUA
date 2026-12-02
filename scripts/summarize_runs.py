"""Summarize native Codex episodes on the host, including interrupted runs with an audit."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def last_audit(path):
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        stream.seek(0, 2)
        end = stream.tell()
        # A running writer may have only partially flushed the final record.
        size = min(end, 16384)
        while size:
            stream.seek(end - size)
            lines = stream.read(size).splitlines()
            for line in reversed(lines if size == end else lines[1:]):
                try:
                    return json.loads(line)
                except ValueError:
                    pass
            if size == end:
                break
            size = min(end, size * 2)
    return {}


def summarize(root):
    rows = []
    counts = defaultdict(Counter)
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        report = directory / "task-result.json"
        if report.is_file():
            data = json.loads(report.read_text())
            if data.get("mode") != "openrua_codex":
                continue
        elif ".codex." in directory.name:
            data = last_audit(directory / "bridge.jsonl")
        else:
            continue
        if "task" not in data:
            continue
        row = {key: data.get(key) for key in ("task", "seed", "layout", "step", "max_actions", "score",
               "episode_success", "elapsed_s", "model", "effort", "renderer", "source_sha256", "requested_depth_backend")}
        row["run"] = directory.name
        row["outcome"] = ("no_final_report" if not report.is_file() else
                          "success" if row["episode_success"] else "interrupted" if data.get("timed_out")
                          or data.get("turn_status") == "interrupted" else "budget_exhausted" if
                          row["step"] is not None and row["step"] == row["max_actions"] else "incomplete")
        rows.append(row)
        group = counts[row["task"]]
        group["episodes"] += 1
        group[row["outcome"]] += 1
    return {"tasks": dict(counts), "episodes": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    print(json.dumps(summarize(parser.parse_args().runs), indent=2))
