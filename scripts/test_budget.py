"""Test budget ratchet for the fast tier.

The fast tier is only useful while it stays fast. This check fails the run when
a test that is NOT marked slow gets slow anyway - the usual way a suite silently
becomes unusable, because whoever adds it has no reason to know the budget.

Run explicitly to refresh the baseline:

    python scripts/test_budget.py --xml .pytest_cache/report-fast.xml --list
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def load_cases(xml_path: Path) -> list[dict]:
    root = ET.parse(xml_path).getroot()
    cases = []
    for tc in root.iter("testcase"):
        classname = tc.get("classname") or ""
        parts = classname.split(".")
        module = parts[1] + ".py" if len(parts) > 1 else classname
        failed = any(child.tag in ("failure", "error") for child in tc)
        cases.append({
            "id": "%s::%s" % (module, tc.get("name")),
            "time": float(tc.get("time") or 0.0),
            "module": module,
            "failed": failed,
        })
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="enforce the fast-tier budget")
    parser.add_argument("--xml", required=True)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--tier", default="fast")
    parser.add_argument("--baseline", default="scripts/test_budget_baseline.json")
    parser.add_argument("--list", action="store_true", help="print current offenders and exit 0")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--advisory", action="store_true",
                        help="report duration findings but exit 0 (structure guards still fail)")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    baseline_path = repo / args.baseline
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))[args.tier]
    except (OSError, KeyError, ValueError):
        print("test budget: no baseline for tier %r at %s - skipping" % (args.tier, baseline_path))
        return 0

    cases = load_cases(Path(args.xml))
    if not cases:
        return 0

    threshold = float(baseline["threshold_seconds"])
    allowed = set(baseline.get("allowed", []))
    fine_budget = float(baseline["total_seconds"])
    slack = float(baseline.get("total_slack", 1.15))

    offenders = sorted((c for c in cases if c["time"] >= threshold), key=lambda c: -c["time"])
    new = [c for c in offenders if c["id"] not in allowed]
    total = sum(c["time"] for c in cases)

    if args.list:
        print("total %.2fs (baseline %.2fs)" % (total, fine_budget))
        for case in offenders:
            mark = "" if case["id"] in allowed else "  <-- new"
            print("  %6.3fs  %s%s" % (case["time"], case["id"], mark))
        return 0

    must_pass = set(baseline.get("must_pass", []))
    broken = [c["id"] for c in cases if c["failed"] and c["module"] in must_pass]

    problems = []
    for case in new:
        problems.append("  %6.3fs  %s" % (case["time"], case["id"]))
    over_total = total > fine_budget * slack

    if not problems and not over_total and not broken:
        if not args.quiet:
            print("test budget ok: %.1fs total, %d test(s) over %.2fs (all baselined)"
                  % (total, len(offenders), threshold))
        return 0

    # Structure guards are deterministic, so they always fail the run. Absolute
    # durations are not: the same fast tier measured 15.5s on an idle machine and
    # 41.9s on the CI agent. Reporting them is useful; failing on them is noise.
    fatal = bool(broken) or (not args.advisory)
    print("", file=sys.stderr)
    print("TEST BUDGET %s" % ("VIOLATED" if fatal else "EXCEEDED (advisory)"), file=sys.stderr)
    if problems:
        print("", file=sys.stderr)
        print("These tests are not marked 'slow' but exceed %.2fs:" % threshold, file=sys.stderr)
        for line in problems:
            print(line, file=sys.stderr)
    if broken:
        print("", file=sys.stderr)
        print("These guard tests must pass before the suite is trusted:", file=sys.stderr)
        for line in broken:
            print("  " + line, file=sys.stderr)
    if over_total:
        print("", file=sys.stderr)
        print("Fast tier total %.1fs exceeds the %.1fs budget (%.1fs * %.2f)."
              % (total, fine_budget * slack, fine_budget, slack), file=sys.stderr)
    if problems or over_total:
        print("", file=sys.stderr)
        print("Pick one, in this order:", file=sys.stderr)
        print("  1. Make it fast (fixture at module scope, fake the I/O, drop the sleep).", file=sys.stderr)
        print("  2. If it genuinely needs real processes, add to the module:", file=sys.stderr)
        print("         pytestmark = [pytest.mark.integration, pytest.mark.slow]", file=sys.stderr)
        print("  3. Only if it must stay in the fast tier, add its node id to", file=sys.stderr)
        print("     %s -> %r -> allowed, and say why in the commit message."
              % (args.baseline, args.tier), file=sys.stderr)
    if broken and not (problems or over_total):
        print("", file=sys.stderr)
        print("These guards protect the fast tier from silently getting slower.", file=sys.stderr)
        print("See tests/test_suite_structure.py for each rule.", file=sys.stderr)
    if not fatal:
        print("", file=sys.stderr)
        print("Not failing this run: absolute durations vary 2-3x between machines.", file=sys.stderr)
        print("Run with -StrictBudget locally to enforce them.", file=sys.stderr)
    return 1 if fatal else 0


if __name__ == "__main__":
    raise SystemExit(main())
