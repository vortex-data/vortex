#!/usr/bin/env python3
"""Retest open fuzzer issues and close those whose crashes no longer reproduce.

Usage:
    python3 close_fixed_fuzzer_issues.py --target file_scan_expr
    python3 close_fixed_fuzzer_issues.py --target file_scan_expr --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass

CLEANUP_MARKER = "Auto-checked by weekly fuzzer issue cleanup"
FUZZ_BINARIES_DIR = "fuzz-binaries"
BUILD_FUZZERS_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build-fuzzers.sh")
_HTTP_GONE_RE = re.compile(r"\bHTTP(?:/\d+(?:\.\d+)?)?\s+(?:404|410)\b")


@dataclass
class FuzzerIssue:
    number: int
    title: str
    target: str
    crash_file: str
    artifact_url: str
    body: str


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
    """Run a command, printing it for visibility."""
    print(f"  $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, **kwargs)


def fetch_open_fuzzer_issues(repo: str) -> list[dict]:
    """Fetch all open issues with the 'fuzzer' label."""
    result = run(
        [
            "gh",
            "issue",
            "list",
            "--repo",
            repo,
            "--label",
            "fuzzer",
            "--state",
            "open",
            "--json",
            "number,title,body,url",
            "--limit",
            "200",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"ERROR: Failed to fetch issues: {result.stderr}", file=sys.stderr)
        sys.exit(1)
    return json.loads(result.stdout)


def parse_issue(issue: dict) -> FuzzerIssue | None:
    """Extract target from an issue title, the rest from its body."""
    body = issue.get("body", "")

    target_match = re.search(r" in (\w+)$", issue.get("title", "").strip())
    crash_file_match = re.search(r"(?:\*\*)?Crash File(?:\*\*)?:\s*`([^`]+)`", body)
    artifact_url_match = re.search(r"(?:\*\*)?Crash Artifact(?:\*\*)?:\s*(https://\S+)", body)

    if not target_match or not crash_file_match:
        return None

    return FuzzerIssue(
        number=issue["number"],
        title=issue["title"],
        target=target_match.group(1),
        crash_file=crash_file_match.group(1),
        artifact_url=artifact_url_match.group(1) if artifact_url_match else "",
        body=body,
    )


def extract_run_id(artifact_url: str) -> str | None:
    """Extract the workflow run ID from an artifact URL like .../runs/12345/..."""
    match = re.search(r"runs/(\d+)", artifact_url)
    return match.group(1) if match else None


def extract_artifact_id(artifact_url: str) -> str | None:
    """Extract the artifact ID from an artifact URL like .../artifacts/67890."""
    match = re.search(r"artifacts/(\d+)", artifact_url)
    return match.group(1) if match else None


def download_artifact(
    repo: str, run_id: str, artifact_id: str | None, artifact_name: str, dest: str
) -> str | None:
    """Download the crash artifact into dest. Returns an error message on failure.

    Download by artifact ID when the URL has one. A re-run of the fuzz workflow uploads a second
    artifact with the same name, and `gh run download --name` then gets the artifact of the
    latest attempt, which does not contain the crash file of the issue.
    """
    if not artifact_id:
        result = run(
            [
                "gh",
                "run",
                "download",
                run_id,
                "--name",
                artifact_name,
                "--repo",
                repo,
                "--dir",
                dest,
            ],
            capture_output=True,
            text=True,
        )
        return result.stderr.strip() if result.returncode != 0 else None

    zip_path = os.path.join(dest, "artifact.zip")
    with open(zip_path, "wb") as zip_file:
        result = run(
            ["gh", "api", f"repos/{repo}/actions/artifacts/{artifact_id}/zip"],
            stdout=zip_file,
            stderr=subprocess.PIPE,
            text=True,
        )
    if result.returncode != 0:
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return result.stderr.strip()

    try:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(dest)
    except zipfile.BadZipFile as exc:
        return f"corrupt zip archive: {exc}"
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)
    return None


def _is_http_gone(result: subprocess.CompletedProcess) -> bool:
    combined = f"{result.stderr or ''}\n{result.stdout or ''}"
    return _HTTP_GONE_RE.search(combined) is not None


def is_artifact_unavailable(
    repo: str, run_id: str, artifact_id: str | None, artifact_name: str
) -> bool:
    """Return True only when GitHub confirms the artifact is expired or deleted (404/410)."""
    if artifact_id:
        result = run(
            ["gh", "api", f"repos/{repo}/actions/artifacts/{artifact_id}"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return _is_http_gone(result)
        try:
            payload = json.loads(result.stdout or "{}")
        except json.JSONDecodeError:
            return False
        return payload.get("expired") is True

    result = run(
        ["gh", "api", f"repos/{repo}/actions/runs/{run_id}/artifacts"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return _is_http_gone(result)
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return False
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list):
        return False
    matching = [a for a in artifacts if isinstance(a, dict) and a.get("name") == artifact_name]
    return not matching or all(a.get("expired") is True for a in matching)


def has_cleanup_comment(repo: str, issue_number: int) -> bool:
    """Check if the issue already has an 'Artifact Unavailable' cleanup comment."""
    result = run(
        [
            "gh",
            "api",
            f"repos/{repo}/issues/{issue_number}/comments",
            "--paginate",
            "--slurp",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return False
    try:
        pages = json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        return False
    for item in pages:
        comments = item if isinstance(item, list) else [item]
        for comment in comments:
            if isinstance(comment, dict) and CLEANUP_MARKER in (comment.get("body") or ""):
                return True
    return False


def close_artifact_unavailable(repo: str, issue_number: int, dry_run: bool) -> None:
    """Comment that the crash artifact is no longer available and close the issue."""
    body = (
        f"## Artifact Unavailable\n\n"
        f"The crash artifact for this issue is no longer available "
        f"(artifacts expire after 30 days). The crash can no longer be "
        f"automatically retested.\n\n"
        f"If this issue is still relevant, please reproduce manually and "
        f"re-open this issue.\n\n"
        f"---\n*{CLEANUP_MARKER}*"
    )
    if dry_run:
        print(f"  [dry-run] Would close #{issue_number} as artifact unavailable")
        return
    run(
        ["gh", "issue", "comment", str(issue_number), "--repo", repo, "--body", body],
        check=True,
    )
    run(
        ["gh", "issue", "close", str(issue_number), "--repo", repo, "--reason", "completed"],
        check=True,
    )


def close_issue_as_fixed(repo: str, issue_number: int, dry_run: bool) -> None:
    """Close the issue with a comment explaining the crash no longer reproduces."""
    body = (
        f"## Crash No Longer Reproduces\n\n"
        f"This crash was retested against the latest `main` branch and "
        f"the fuzzer completed successfully (exit code 0).\n\n"
        f"The underlying bug appears to have been fixed. Closing this issue.\n\n"
        f"If the crash reappears, the fuzzer will automatically open a new issue.\n\n"
        f"---\n*{CLEANUP_MARKER}*"
    )
    if dry_run:
        print(f"  [dry-run] Would close #{issue_number} as fixed")
        return
    run(
        ["gh", "issue", "comment", str(issue_number), "--repo", repo, "--body", body],
        check=True,
    )
    run(
        ["gh", "issue", "close", str(issue_number), "--repo", repo, "--reason", "completed"],
        check=True,
    )


def parse_extra_env(extra_env: str) -> dict[str, str]:
    """Parse space-separated KEY=VALUE assignments into a dict."""
    parsed: dict[str, str] = {}
    for assignment in extra_env.split():
        if "=" not in assignment:
            raise ValueError(f"Invalid EXTRA_ENV entry (expected KEY=VALUE): {assignment!r}")
        key, value = assignment.split("=", 1)
        parsed[key] = value
    return parsed


def build_fuzz_target(target: str, features: str = "") -> bool:
    """Build the fuzz target once with AddressSanitizer and debug assertions."""
    print(f"\nBuilding fuzz target: {target}")
    env = os.environ.copy()
    env["NIGHTLY_TOOLCHAIN"] = env.get("NIGHTLY_TOOLCHAIN", "nightly")
    env["FUZZ_TARGET"] = target
    if features:
        env["EXTRA_FEATURES"] = features
    else:
        env.pop("EXTRA_FEATURES", None)
    result = run([BUILD_FUZZERS_SCRIPT], env=env)
    return result.returncode == 0


def retest_crash(
    target: str,
    crash_path: str,
    features: str = "",
    extra_env: str = "",
    timeout_secs: int = 120,
) -> str:
    """Run the fuzz target with the crash file. Returns 'fixed', 'reproduces', or 'timeout'."""
    del features
    env = os.environ.copy()
    env.setdefault("RUST_BACKTRACE", "1")
    effective_extra_env = extra_env if extra_env else env.get("EXTRA_ENV", "")
    if effective_extra_env:
        env.update(parse_extra_env(effective_extra_env))
    rss_limit_mb = 2048 if os.path.basename(crash_path).startswith("oom-") else 0
    binary = os.path.join(FUZZ_BINARIES_DIR, target)
    cmd = [binary, crash_path, "-runs=1", f"-rss_limit_mb={rss_limit_mb}"]
    try:
        result = run(
            cmd,
            env=env,
            timeout=timeout_secs,
        )
        if result.returncode == 0:
            return "fixed"
        return "reproduces"
    except subprocess.TimeoutExpired:
        return "timeout"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retest open fuzzer issues and close fixed ones.",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Fuzz target to process (e.g., file_scan_expr)",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        help="GitHub repository (owner/name). Defaults to $GITHUB_REPOSITORY.",
    )
    parser.add_argument(
        "--features",
        default="",
        help="Extra Cargo features to enable when building and running the target (e.g., cuda).",
    )
    parser.add_argument(
        "--extra-env",
        default=os.environ.get("EXTRA_ENV", ""),
        help="Space-separated KEY=VALUE environment pairs for crash execution.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions without modifying issues.",
    )
    args = parser.parse_args()

    if not args.repo:
        print("ERROR: --repo is required (or set GITHUB_REPOSITORY)", file=sys.stderr)
        sys.exit(1)

    print(f"Processing fuzzer issues for target={args.target} in {args.repo}")
    if args.dry_run:
        print("DRY RUN: no issues will be modified\n")

    # 1. Fetch open fuzzer issues
    raw_issues = fetch_open_fuzzer_issues(args.repo)
    print(f"Found {len(raw_issues)} open fuzzer issue(s)")

    # 2. Parse and filter to matching target
    issues: list[FuzzerIssue] = []
    for raw in raw_issues:
        parsed = parse_issue(raw)
        if parsed and parsed.target == args.target:
            issues.append(parsed)

    print(f"Found {len(issues)} issue(s) matching target={args.target}\n")
    if not issues:
        print("Nothing to do.")
        return

    # 3. Build the fuzz target once
    if not build_fuzz_target(args.target, features=args.features):
        print("ERROR: Failed to build fuzz target", file=sys.stderr)
        sys.exit(1)
    print()

    # 4. Process each issue
    summary: dict[str, list[int]] = {
        "closed": [],
        "still_reproduces": [],
        "artifact_unavailable": [],
        "timeout": [],
        "error": [],
    }

    for issue in issues:
        print(f"--- Issue #{issue.number}: {issue.title}")

        # Extract run ID from artifact URL
        if not issue.artifact_url:
            print("  No artifact URL found in issue body")
            if not has_cleanup_comment(args.repo, issue.number):
                close_artifact_unavailable(args.repo, issue.number, args.dry_run)
            else:
                print("  Already commented about artifact unavailability, skipping")
            summary["artifact_unavailable"].append(issue.number)
            continue

        run_id = extract_run_id(issue.artifact_url)
        if not run_id:
            print(f"  Could not extract run ID from: {issue.artifact_url}")
            summary["error"].append(issue.number)
            continue

        # Download artifact into a temp directory
        artifact_id = extract_artifact_id(issue.artifact_url)
        artifact_name = f"{args.target}-crash-artifacts"
        with tempfile.TemporaryDirectory() as tmpdir:
            dl_error = download_artifact(
                args.repo,
                run_id,
                artifact_id,
                artifact_name,
                tmpdir,
            )

            if dl_error is not None:
                print(f"  Artifact download failed: {dl_error}")
                if is_artifact_unavailable(args.repo, run_id, artifact_id, artifact_name):
                    if not has_cleanup_comment(args.repo, issue.number):
                        close_artifact_unavailable(args.repo, issue.number, args.dry_run)
                    else:
                        print("  Already commented about artifact unavailability, skipping")
                    summary["artifact_unavailable"].append(issue.number)
                else:
                    print("  Artifact is not confirmed unavailable; skipping transient failure")
                    summary["error"].append(issue.number)
                continue

            # Locate crash file
            crash_path = os.path.join(tmpdir, args.target, issue.crash_file)
            if not os.path.isfile(crash_path):
                # Try without target subdirectory (artifact structure may vary)
                crash_path = os.path.join(tmpdir, issue.crash_file)
                if not os.path.isfile(crash_path):
                    print(f"  Crash file not found: {issue.crash_file}")
                    summary["error"].append(issue.number)
                    continue

            # Retest
            print(f"  Retesting crash file: {issue.crash_file}")
            result = retest_crash(
                args.target,
                crash_path,
                features=args.features,
                extra_env=args.extra_env,
            )

            if result == "fixed":
                print("  Crash NO LONGER reproduces — closing issue")
                close_issue_as_fixed(args.repo, issue.number, args.dry_run)
                summary["closed"].append(issue.number)
            elif result == "reproduces":
                print("  Crash STILL reproduces — leaving open")
                summary["still_reproduces"].append(issue.number)
            elif result == "timeout":
                print("  Retest TIMED OUT — skipping")
                summary["timeout"].append(issue.number)

        print()

    # 5. Print summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Closed (fixed):          {summary['closed'] or 'none'}")
    print(f"  Still reproduces:        {summary['still_reproduces'] or 'none'}")
    print(f"  Artifact unavailable:    {summary['artifact_unavailable'] or 'none'}")
    print(f"  Timeout:                 {summary['timeout'] or 'none'}")
    print(f"  Error:                   {summary['error'] or 'none'}")


if __name__ == "__main__":
    main()
