#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import json
import os
import re
import subprocess
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree

from jinja2 import Environment

REPO = os.environ["GH_REPO"]
TARGET = os.environ.get("FUZZ_TARGET")
LABEL = "fuzzer" if TARGET else "hegel-bug"
SKIPPED_PATHS = ("/", "vortex-error/", "vortex-buffer/")
FRAME = re.compile(
    r"^\s+\d+: (?P<rust>.+)\n\s+at \./(?P<rust_path>[^:\n]+):(?P<rust_line>\d+)"
    r"|^\s*#\d+ 0x[0-9a-f]+ in (?P<native>.+) "
    r"/home/runner/work/[^/]+/[^/]+/(?P<native_path>[^:\n]+)"
    r":(?P<native_line>\d+)",
    re.M,
)
PANIC = re.compile(
    r"panicked at ([^\n]+):\d+:\n"
    r"(.*?)(?=\nBacktrace:|\nstack backtrace:|\n\n|\Z)",
    re.S,
)
SANITIZER = re.compile(r"ERROR: ()(\w+: [^\n]+)")
STACKS = [
    re.compile(r"^stack backtrace:\n((?:[ \t]+[^\n]+\n?)+)", re.M),
    re.compile(r"^Backtrace:\n((?:[ \t]+[^\n]+\n?)+)", re.M),
    re.compile(r"((?:^[ \t]*#\d+ 0x[^\n]+\n?)+)", re.M),
]
HARNESS = re.compile(r"^Running: [^\n]*\n(.*?)^(?:thread |=+$|==\d+==)", re.M | re.S)
META = re.compile(r"<!-- fuzz (\{.*\}) -->")
SEEN = "<!-- fuzzer-recurrence-tracker -->"
FIX_STATE = re.compile(r"<!-- fuzzer-fix-state: (\w+) -->")
FIX_RETRY_INTERVAL = timedelta(hours=24)
MESSAGE_LIMIT = 20000


def gh(command: str, *args: str) -> str:
    command = ["gh", *command.split(), *args]
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout


def function_name(frame: str) -> str:
    previous = None
    while previous != frame:
        previous, frame = frame, re.sub(r"<[^<>]*>", "", frame)
    parts = [part for part in frame.split("::") if part and not part.startswith("{")]
    return parts[-1].strip() if parts else ""


def first_frame(log: str) -> tuple[str, str, str] | None:
    for frame in FRAME.finditer(log):
        path = frame["rust_path"] or frame["native_path"]
        function = function_name(frame["rust"] or frame["native"])
        if function and not path.startswith(SKIPPED_PATHS):
            return path, function, frame["rust_line"] or frame["native_line"]
    return None


def stack_trace(log: str) -> str:
    stacks = (pattern.search(log) for pattern in STACKS)
    found = next((stack for stack in stacks if stack), None)
    return found[1].rstrip()[:MESSAGE_LIMIT] if found else ""


def read_crash(log: str, file: str) -> dict[str, str] | None:
    message = PANIC.search(log) or SANITIZER.search(log)
    frame = first_frame(log)
    if not message and not frame:
        return None
    kind = file.split("-")[0]
    harness = HARNESS.search(log)
    if not frame:
        key = location = f"{TARGET}:{kind}"
        if message and message[1].startswith(SKIPPED_PATHS):
            summary = message[2].strip().split("\n")[0][:200]
            key = f"{TARGET}:{re.sub(r'0x[0-9a-f]+|[0-9]+', 'N', summary)}"
        elif message and message[1]:
            location = message[1]
            key = f"{TARGET}:{location.rsplit(':', 1)[0]}"
    else:
        path, function, line = frame
        location = f"{path}:{line}"
        if message and message[1] and not message[1].startswith(SKIPPED_PATHS):
            location = message[1]
        key = f"{path}:{function}"
        if path.startswith("fuzz/"):
            key = f"{TARGET}:{key}"
    return {
        "file": file,
        "key": key,
        "location": location,
        "title": frame[1] if frame else kind,
        "message": message[2].strip()[:MESSAGE_LIMIT] if message else kind,
        "stack": stack_trace(log),
        "harness": harness[1].strip()[:MESSAGE_LIMIT] if harness else "",
    }


def read_crashes() -> Iterator[dict[str, str]]:
    for log in sorted(Path("logs/fuzz_repro").glob("*.log")):
        crash = read_crash(log.read_text(errors="replace"), log.stem)
        if crash is not None:
            yield crash


def read_failures() -> Iterator[dict[str, str]]:
    for report in sorted(Path("logs").glob("*/junit.xml")):
        for case in ElementTree.parse(report).iter("testcase"):
            failure = case.find("failure")
            if failure is None:
                continue
            package, test = case.get("classname"), case.get("name")
            log = case.findtext("system-err") or failure.get("message") or ""
            panic = PANIC.search(log)
            yield {
                "file": test,
                "key": f"{package}:{test}",
                "location": panic[1] if panic else package,
                "title": test,
                "target": package,
                "message": log.strip()[-MESSAGE_LIMIT:],
            }


def read_meta(body: str) -> dict | None:
    found = META.findall(body or "")
    return json.loads(found[-1]) if found else None


def comments(issue: int) -> list[dict]:
    pages = json.loads(gh(f"api repos/{REPO}/issues/{issue}/comments --paginate --slurp"))
    return [comment for page in pages for comment in page]


def count_recurrence(issue: int, existing: list[dict]) -> None:
    comment = next((comment for comment in existing if SEEN in comment["body"]), None)
    seen = re.search(r"Seen \*\*(\d+)\*\*", comment["body"]) if comment else None
    count = int(seen[1]) + 1 if seen else 1
    body = f"Seen **{count}** time{'s' if count != 1 else ''}\n\n{SEEN}"
    if comment:
        gh(
            f"api repos/{REPO}/issues/comments/{comment['id']} -X PATCH -f",
            f"body={body}",
        )
    else:
        gh(f"api repos/{REPO}/issues/{issue}/comments -f", f"body={body}")
    print(f"Counted recurrence {count} on #{issue}")


def fix_attempt_due(existing: list[dict]) -> bool:
    for comment in existing:
        state = FIX_STATE.search(comment["body"])
        if not state:
            continue
        if state[1] != "retry":
            return False
        updated = datetime.fromisoformat(comment["updated_at"].replace("Z", "+00:00"))
        return datetime.now(timezone.utc) - updated >= FIX_RETRY_INTERVAL
    return True


def render(crash: dict[str, str]) -> str:
    target = crash.get("target", TARGET)
    meta = {
        "key": crash["key"],
        "target": target,
        "file": crash["file"],
        "run": int(os.environ["GITHUB_RUN_ID"]),
    }
    if TARGET:
        meta["artifact"] = int(os.environ["ARTIFACT_URL"].split("/")[9])
    template = Path(__file__).with_name("new-issue.md").read_text()
    environment = Environment(keep_trailing_newline=True, trim_blocks=True, lstrip_blocks=True)
    return environment.from_string(template).render(
        crash=crash,
        meta=json.dumps(meta),
        repo=f"https://github.com/{REPO}",
        slug=REPO,
        run=meta["run"],
        target=target,
        hegel=not TARGET,
        branch=os.environ["BRANCH"],
        commit=os.environ["COMMIT"],
        rss_limit_mb=2048 if crash["file"].startswith("oom-") else 0,
    )


def create_issue(crash: dict[str, str]) -> int:
    body = Path("issue-body.md")
    body.write_text(render(crash))
    kind = "Fuzzing Crash" if TARGET else "Hegel Failure"
    title = f"{kind}: {crash['title']} in {crash.get('target', TARGET)}"
    url = gh(f"issue create -l bug,{LABEL} -F {body} -t", title)
    print(f"Created {url.strip()}")
    return int(url.strip().rstrip("/").split("/")[-1])


def main() -> int:
    listed = gh(f"issue list -l {LABEL} -s open -L 500 --json number,body")
    issues: dict[str, int] = {}
    for issue in json.loads(listed):
        meta = read_meta(issue["body"])
        if meta:
            issues.setdefault(meta["key"], issue["number"])

    status = 0
    fix_issue = None
    for crash in read_crashes() if TARGET else read_failures():
        try:
            issue = issues.get(crash["key"])
            if issue is None:
                issue = issues[crash["key"]] = create_issue(crash)
                due = True
            else:
                existing = comments(issue)
                count_recurrence(issue, existing)
                due = fix_attempt_due(existing)
        except subprocess.CalledProcessError as error:
            warning = f"::warning::Failed to report {crash['file']}"
            print(f"{warning}: {error.stderr}")
            status = 1
            continue
        if due and fix_issue is None:
            fix_issue = issue
    if fix_issue is not None:
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write(f"fix_issue_number={fix_issue}\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
