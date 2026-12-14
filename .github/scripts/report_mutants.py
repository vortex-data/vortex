#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

LIMIT = 60000
REPO = os.environ.get("GITHUB_REPOSITORY", "")
SHA = os.environ.get("GITHUB_SHA", "HEAD")
RUN_ID = os.environ.get("GITHUB_RUN_ID", "")
REPO_URL = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{REPO}"
RUN_URL = f"{REPO_URL}/actions/runs/{RUN_ID}"
Mutant = dict[str, Any]


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def load(out: Path) -> dict[str, Mutant]:
    path = out / "outcomes.json"
    mutants = {}
    for outcome in json.loads(path.read_text())["outcomes"] if path.exists() else []:
        if outcome["scenario"] == "Baseline":
            continue
        mutant = outcome["scenario"]["Mutant"]
        mutant["missed"] = outcome["summary"] in ("MissedMutant", "Timeout")
        mutant["diff"] = (out / outcome["diff_path"]).read_text()
        mutants[mutant["name"]] = mutant
    return mutants


def body(text: str, mutants: list[Mutant]) -> str:
    for index, mutant in enumerate(mutants):
        file, start = mutant["file"], mutant["span"]["start"]
        where = f"{start['line']}:{start['column']}"
        block = (
            f"\n#### [{file}:{where}]({REPO_URL}/blob/{SHA}/{file}#L{start['line']})\n\n"
            f"`{mutant['name'].removeprefix(f'{file}:{where}: ')}`\n\n"
            f"```diff\n{mutant['diff']}```\n\n"
            f"```\ncargo mutants -f {file} -F ':{where}:'\n```\n"
        )
        if len(text) + len(block) > LIMIT:
            return f"{text}\n{len(mutants) - index} more mutants are in artifacts\n"
        text += block
    return text


def issues(shards: list[Path]) -> None:
    missed: dict[str, list[Mutant]] = defaultdict(list)
    for shard in shards:
        for mutant in load(shard).values():
            if mutant["missed"]:
                missed[mutant["package"]].append(mutant)

    found = json.loads(gh("api", f"repos/{REPO}/actions/runs/{RUN_ID}/artifacts"))["artifacts"]
    artifacts = "\n".join(f"- [{a['name']}]({RUN_URL}/artifacts/{a['id']})" for a in found)
    search = ["--search", "cargo mutants in:title", "--json", "number,title", "--limit", "200"]
    numbers = {i["title"]: str(i["number"]) for i in json.loads(gh("issue", "list", *search))}
    for package, mutants in sorted(missed.items()):
        print(f"{package}: {len(mutants)} mutants survive the tests.\n")
        title = f"cargo mutants: missed mutants in {package}"
        text = body(
            f"The nightly [run]({RUN_URL}) at {SHA} found {len(mutants)} mutants in `{package}` "
            f"that survive the tests. They are in code that changed during the last day.\n\n"
            f"Artifacts:\n\n{artifacts}\n",
            mutants,
        )
        if title in numbers:
            gh("issue", "comment", numbers[title], "--body", text)
        else:
            gh("issue", "create", "--title", title, "--body", text)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        missed = [mutant for mutant in load(Path(sys.argv[2])).values() if mutant["missed"]]
        print(body(f"{len(missed)} mutants survive tests.\n", missed))
    else:
        issues([Path(arg) for arg in sys.argv[2:]])
