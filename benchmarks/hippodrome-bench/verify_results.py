#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Verify all 57 Hippodrome queries against either:
  1. A local Parquet file (e.g. otel_logs_100k/part_000.parquet) computing exact ground truth, OR
  2. DuckDB's 1B reference log (.results.log.gz) + exact predicate verification on Q68-Q83!
"""
import gzip
import re
import sys
from calendar import timegm
from collections import Counter

COMMON_57 = (
    list(range(1, 13))
    + list(range(14, 22))
    + list(range(25, 33))
    + list(range(54, 59))
    + list(range(60, 84))
)

TOK_RE = re.compile(r"[a-z0-9]+")
TS_RE = re.compile(r"(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d):(\d\d)(?:\.(\d{1,9}))?")


def tokenize(body: str) -> list[str]:
    s = (body or "").replace("\u0130", "i").replace("\u212a", "k").lower()
    return TOK_RE.findall(s)


def has_phrase(toks: list[str], phrase: list[str]) -> bool:
    m = len(phrase)
    for i in range(len(toks) - m + 1):
        if toks[i : i + m] == phrase:
            return True
    return False


def parse_ts_ns(s: str) -> tuple[int, int]:
    m = TS_RE.search(s)
    if not m:
        raise ValueError(f"bad ts: {s!r}")
    y, mo, d, h, mi, se, frac = m.groups()
    frac = frac or ""
    ns = timegm((int(y), int(mo), int(d), int(h), int(mi), int(se))) * 10**9 + int(
        frac.ljust(9, "0") or 0
    )
    return ns, len(frac)


def parse_log(path: str) -> dict[int, list[str]]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        text = f.read()
    out: dict[int, list[str]] = {}
    for blk in re.split(r"(?=^===== Q\d+ )", text, flags=re.M):
        blk = blk.strip()
        if not blk:
            continue
        m = re.match(r"===== Q(\d+) \(rows: (\d+)\) =====", blk)
        if not m:
            continue
        qid = int(m.group(1))
        lines = blk.splitlines()
        idx = lines.index("----- result -----")
        out[qid] = lines[idx + 1 :]
    return out


def match_recent_pred(qid: int, ts_ns: int, svc: str, sev: str, body: str) -> bool:
    toks = tokenize(body)
    tset = set(toks)
    base = 1_758_585_600_000_000_000
    w30 = (base, base + 30 * 60 * 10**9)
    w6h = (base, base + 360 * 60 * 10**9)
    q = qid if qid <= 75 else qid - 8
    if q == 68:
        return w30[0] <= ts_ns <= w30[1] and svc == "checkout" and "failed" in tset and "order" in tset
    if q == 69:
        # SeverityNumber >= 13 -> warn/error/fatal (not info/debug/trace)
        return w30[0] <= ts_ns <= w30[1] and bool(tset & {"error", "failed", "charge"})
    if q == 70:
        return w6h[0] <= ts_ns <= w6h[1] and "error" in tset
    if q == 71:
        return w6h[0] <= ts_ns <= w6h[1] and has_phrase(toks, ["failed", "to", "place", "order"])
    if q == 72:
        return w30[0] <= ts_ns <= w30[1] and svc == "payment" and "charge" in tset
    if q == 73:
        return w30[0] <= ts_ns <= w30[1] and svc == "cart"
    if q == 74:
        return w6h[0] <= ts_ns <= w6h[1] and any(t.startswith("charg") for t in tset)
    if q == 75:
        return w30[0] <= ts_ns <= w30[1] and bool(tset & {"connection", "request", "conversion"})
    raise ValueError(qid)


def verify_against_ref_log(got_path: str, ref_path: str) -> bool:
    got = parse_log(got_path)
    ref = parse_log(ref_path)
    ok = 0
    failed = []

    for qid in COMMON_57:
        if qid not in got:
            failed.append((qid, "MISSING in got"))
            continue
        if qid not in ref:
            failed.append((qid, "MISSING in ref"))
            continue
        g_lines = got[qid]
        r_lines = ref[qid]

        if qid <= 32:
            if g_lines == r_lines:
                ok += 1
            else:
                failed.append((qid, f"COUNT mismatch: got={g_lines} ref={r_lines}"))
        elif 54 <= qid <= 67:
            # Parse group-by rows; compare exact (key, count) multiset!
            def norm_gb(lines):
                items = []
                for l in lines:
                    parts = l.split("\t")
                    key = tuple(parts[:-1])
                    cnt = int(parts[-1])
                    items.append((key, cnt))
                return Counter(items)

            gc = norm_gb(g_lines)
            rc = norm_gb(r_lines)
            if gc == rc:
                ok += 1
            else:
                failed.append((qid, f"GROUP BY mismatch:\n  got={sorted(gc.items())[:5]}\n  ref={sorted(rc.items())[:5]}"))
        elif 68 <= qid <= 75:
            # Compare exact top-100 timestamps at ref's precision (DuckDB prints us -> 6 digits)
            if len(g_lines) != len(r_lines):
                failed.append((qid, f"RECENT_ORDERED row count {len(g_lines)} != {len(r_lines)}"))
                continue
            r_ts = [parse_ts_ns(l.split("\t", 1)[0]) for l in r_lines]
            g_ts = [parse_ts_ns(l.split("\t", 1)[0]) for l in g_lines]
            r_digits = max(d for _, d in r_ts)
            unit = 10 ** (9 - r_digits)
            r_trunc = sorted([v // unit for v, _ in r_ts], reverse=True)
            g_trunc = sorted([v // unit for v, _ in g_ts], reverse=True)
            # Also verify every returned row matches the query predicate!
            pred_ok = True
            for l in g_lines:
                parts = l.split("\t", 3)
                ts_ns, _ = parse_ts_ns(parts[0])
                body = parts[3].replace("\\t", "\t").replace("\\n", "\n")
                if not match_recent_pred(qid, ts_ns, parts[1], parts[2], body):
                    pred_ok = False
                    break
            if g_trunc == r_trunc and pred_ok:
                ok += 1
            else:
                failed.append((qid, f"RECENT_ORDERED mismatch (pred_ok={pred_ok}): got_head={g_trunc[:5]} ref_head={r_trunc[:5]} got_tail={g_trunc[-3:]} ref_tail={r_trunc[-3:]}"))
        else:
            # Q76-Q83: unordered LIMIT 100 — check exact row count AND every row satisfies predicate!
            if len(g_lines) != len(r_lines):
                failed.append((qid, f"RECENT_UNORDERED row count {len(g_lines)} != {len(r_lines)}"))
                continue
            bad = 0
            for l in g_lines:
                parts = l.split("\t", 3)
                ts_ns, _ = parse_ts_ns(parts[0])
                body = parts[3].replace("\\t", "\t").replace("\\n", "\n")
                if not match_recent_pred(qid, ts_ns, parts[1], parts[2], body):
                    bad += 1
            if bad == 0:
                ok += 1
            else:
                failed.append((qid, f"RECENT_UNORDERED {bad} rows failed predicate"))

    print(f"Verified {ok}/{len(COMMON_57)} queries EXACT MATCH")
    for qid, msg in failed:
        print(f"  FAIL Q{qid:02d}: {msg}")
    return len(failed) == 0


def verify_against_parquet(got_path: str, parquet_path: str) -> bool:
    import pyarrow.parquet as pq

    tbl = pq.read_table(
        parquet_path,
        columns=["Timestamp", "ServiceName", "SeverityText", "SeverityNumber", "ScopeName", "Body"],
    )
    ts_list = tbl["Timestamp"].cast("int64").to_pylist()
    svc_list = tbl["ServiceName"].to_pylist()
    sev_list = tbl["SeverityText"].to_pylist()
    sevn_list = tbl["SeverityNumber"].to_pylist()
    scope_list = tbl["ScopeName"].to_pylist()
    body_list = tbl["Body"].to_pylist()
    toks_list = [tokenize(b) for b in body_list]
    tset_list = [set(t) for t in toks_list]

    n = len(ts_list)
    base = 1_758_585_600_000_000_000
    w30 = (base, base + 30 * 60 * 10**9)
    w6h = (base, base + 360 * 60 * 10**9)

    def rows_where(fn):
        return [i for i in range(n) if fn(i)]

    def count_where(fn):
        return sum(1 for i in range(n) if fn(i))

    c_che_re = re.compile(r"^c[a-z0-9]che$")
    pred_map = {
        1: lambda i: "error" in tset_list[i],
        2: lambda i: "payment" in tset_list[i],
        3: lambda i: "failed" in tset_list[i] and "order" in tset_list[i],
        4: lambda i: {"failed", "charge", "card", "cache"}.issubset(tset_list[i]),
        5: lambda i: {"failed", "send", "order", "confirmation", "email", "service", "expected", "post"}.issubset(tset_list[i]),
        6: lambda i: bool(tset_list[i] & {"error", "failed"}),
        7: lambda i: bool(tset_list[i] & {"connection", "request", "conversion", "post"}),
        8: lambda i: bool(tset_list[i] & {"payment", "exception", "refused", "send", "confirmation", "email", "expected", "deadline"}),
        9: lambda i: len(tset_list[i] & {"error", "failed", "charge", "cache"}) >= 2,
        10: lambda i: has_phrase(toks_list[i], ["place", "order"]),
        11: lambda i: has_phrase(toks_list[i], ["failed", "to", "place", "order"]),
        12: lambda i: has_phrase(toks_list[i], ["post", "to", "email", "service", "expected", "200", "got", "500"]),
        14: lambda i: has_phrase(toks_list[i], ["failed", "to", "place", "order"]) or "charge" in tset_list[i],
        15: lambda i: has_phrase(toks_list[i], ["failed", "to", "place", "order"]) and "charge" in tset_list[i],
        16: lambda i: any(t.startswith("charg") for t in tset_list[i]),
        17: lambda i: any(t.startswith("ord") for t in tset_list[i]),
        18: lambda i: any(t.startswith("conn") for t in tset_list[i]),
        19: lambda i: any(c_che_re.match(t) for t in tset_list[i]),
        20: lambda i: any(t.startswith("conn") for t in tset_list[i]),
        21: lambda i: any(t.startswith("charg") for t in tset_list[i]),
        25: lambda i: any(t.startswith("conn") for t in tset_list[i]),
        26: lambda i: any(t.endswith("tion") for t in tset_list[i]),
        27: lambda i: any("nnec" in t for t in tset_list[i]),
        28: lambda i: "error" in tset_list[i] and "cache" not in tset_list[i],
        29: lambda i: bool(tset_list[i] & {"error", "failed"}) and "charge" not in tset_list[i],
        30: lambda i: "error" in tset_list[i] and w6h[0] <= ts_list[i] <= w6h[1],
        31: lambda i: svc_list[i] == "frontend" and "failed" in tset_list[i] and w6h[0] <= ts_list[i] <= w6h[1],
        32: lambda i: bool(tset_list[i] & {"payment", "exception", "refused", "send", "confirmation", "email", "expected", "deadline"}) and w6h[0] <= ts_list[i] <= w6h[1],
        54: lambda i: bool(tset_list[i] & {"error", "failed"}),
        55: lambda i: "charge" in tset_list[i],
        56: lambda i: "failed" in tset_list[i] and "order" in tset_list[i],
        57: lambda i: bool(tset_list[i] & {"error", "failed"}),
        58: lambda i: any(t.startswith("charg") for t in tset_list[i]),
        60: lambda i: bool(tset_list[i] & {"error", "failed"}),
        61: lambda i: "error" in tset_list[i],
        62: lambda i: "failed" in tset_list[i] and "order" in tset_list[i],
        63: lambda i: has_phrase(toks_list[i], ["failed", "to", "place", "order"]),
        64: lambda i: bool(tset_list[i] & {"error", "failed", "charge"}),
        65: lambda i: "error" in tset_list[i],
        66: lambda i: svc_list[i] == "frontend" and "failed" in tset_list[i],
        67: lambda i: bool(tset_list[i] & {"error", "failed"}),
        68: lambda i: svc_list[i] == "checkout" and "failed" in tset_list[i] and "order" in tset_list[i] and w30[0] <= ts_list[i] <= w30[1],
        69: lambda i: bool(tset_list[i] & {"error", "failed", "charge"}) and sevn_list[i] >= 13 and w30[0] <= ts_list[i] <= w30[1],
        70: lambda i: "error" in tset_list[i] and w6h[0] <= ts_list[i] <= w6h[1],
        71: lambda i: has_phrase(toks_list[i], ["failed", "to", "place", "order"]) and w6h[0] <= ts_list[i] <= w6h[1],
        72: lambda i: svc_list[i] == "payment" and "charge" in tset_list[i] and w30[0] <= ts_list[i] <= w30[1],
        73: lambda i: svc_list[i] == "cart" and w30[0] <= ts_list[i] <= w30[1],
        74: lambda i: any(t.startswith("charg") for t in tset_list[i]) and w6h[0] <= ts_list[i] <= w6h[1],
        75: lambda i: bool(tset_list[i] & {"connection", "request", "conversion"}) and w30[0] <= ts_list[i] <= w30[1],
    }
    for qid in range(76, 84):
        pred_map[qid] = pred_map[qid - 8]

    got = parse_log(got_path)
    ok = 0
    failed = []
    for qid in COMMON_57:
        g_lines = got.get(qid)
        if g_lines is None:
            failed.append((qid, "MISSING"))
            continue
        fn = pred_map[qid]
        if qid <= 32:
            want = count_where(fn)
            g = int(g_lines[0])
            if g == want:
                ok += 1
            else:
                failed.append((qid, f"got={g} want={want}"))
        elif qid in (54, 55, 56, 66):
            want = Counter(sev_list[i] for i in rows_where(fn))
            g = Counter({l.split("\t")[0]: int(l.split("\t")[1]) for l in g_lines})
            if g == want:
                ok += 1
            else:
                failed.append((qid, f"got={g} want={want}"))
        elif qid in (57, 58, 60):
            want = Counter(scope_list[i] for i in rows_where(fn))
            if qid in (57, 58):
                want = dict(want.most_common(20))
            g = {l.split("\t")[0]: int(l.split("\t")[1]) for l in g_lines}
            if g == dict(want):
                ok += 1
            else:
                failed.append((qid, f"got={g} want={want}"))
        elif qid in (61, 62, 63, 64, 65):
            want = Counter((ts_list[i] // (60 * 10**9)) * (60 * 10**9) for i in rows_where(fn))
            g = Counter({parse_ts_ns(l.split("\t")[0])[0]: int(l.split("\t")[1]) for l in g_lines})
            if g == want:
                ok += 1
            else:
                failed.append((qid, f"got={g} want={want}"))
        elif qid == 67:
            want = Counter((sev_list[i], scope_list[i]) for i in rows_where(fn))
            want = dict(want.most_common(20))
            g = {(l.split("\t")[0], l.split("\t")[1]): int(l.split("\t")[2]) for l in g_lines}
            if g == want:
                ok += 1
            else:
                failed.append((qid, f"got={g} want={want}"))
        elif 68 <= qid <= 75:
            want_ts = sorted([ts_list[i] for i in rows_where(fn)], reverse=True)[:100]
            g_ts = [parse_ts_ns(l.split("\t", 1)[0])[0] for l in g_lines]
            if g_ts == want_ts:
                ok += 1
            else:
                failed.append((qid, f"RECENT_ORDERED ns mismatch: len got={len(g_ts)} want={len(want_ts)} head got={g_ts[:3]} want={want_ts[:3]}"))
        else:
            want_len = min(100, count_where(fn))
            if len(g_lines) != want_len:
                failed.append((qid, f"RECENT_UNORDERED len got={len(g_lines)} want={want_len}"))
                continue
            bad = 0
            for l in g_lines:
                parts = l.split("\t", 3)
                ts_ns, _ = parse_ts_ns(parts[0])
                body = parts[3].replace("\\t", "\t").replace("\\n", "\n")
                if not match_recent_pred(qid, ts_ns, parts[1], parts[2], body):
                    bad += 1
            if bad == 0:
                ok += 1
            else:
                failed.append((qid, f"RECENT_UNORDERED {bad} bad rows"))

    print(f"Verified {ok}/{len(COMMON_57)} queries EXACT MATCH against {parquet_path}")
    for qid, msg in failed:
        print(f"  FAIL Q{qid:02d}: {msg}")
    return len(failed) == 0


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "--parquet":
        sys.exit(0 if verify_against_parquet(sys.argv[2], sys.argv[3]) else 1)
    elif mode == "--ref-log":
        sys.exit(0 if verify_against_ref_log(sys.argv[2], sys.argv[3]) else 1)
    else:
        print("Usage: verify_results.py [--parquet <got.log> <part.parquet> | --ref-log <got.log> <ref.log.gz>]")
        sys.exit(2)
