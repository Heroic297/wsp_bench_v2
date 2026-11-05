"""Compare a local calibration reproduction against the committed one.

    python scripts/compare_calibration.py results/calibration_laptop
Prints every editor x arm row and flags rows where n differs or mean S differs by > 0.02.
"""
import re
import sys


def means(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        m = re.match(r"\| (\w+) \| \w+ \| (k\d+) \| (\d+) \| ([-\d.]+)", line)
        if m:
            out[(m[1], m[2])] = (int(m[3]), float(m[4]))
    return out


a = means("results/calibration/report/report.md")
b = means(f"{sys.argv[1] if len(sys.argv) > 1 else 'results/calibration_laptop'}/report/report.md")
flag = 0
for k in sorted(set(a) | set(b)):
    x, y = a.get(k), b.get(k)
    bad = x is None or y is None or x[0] != y[0] or abs(x[1] - y[1]) > 0.02
    flag += bad
    print(f"{'FLAG ' if bad else '     '}{k[0]:18s} {k[1]:5s} committed {x}  local {y}")
print(f"{flag} flagged rows of {len(set(a) | set(b))}")
