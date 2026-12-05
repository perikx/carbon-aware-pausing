import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
a = {r["freigabe_utc"]: r for r in rows if r["lauf"] == "6h-12h-band30"}
b = {r["freigabe_utc"]: r for r in rows if r["lauf"].startswith("14h-22h")}
ka, kb = sorted(a), sorted(b)
import datetime as dt
t0 = dt.datetime.fromisoformat(ka[0])
def at(d, h):
    return d.get((t0 + dt.timedelta(hours=h)).isoformat())
arm = "d-vorsichtig_pause"
n = none = 0
for h in range(0, 5000):
    xs = [at(a, h), at(a, h + 97), at(b, h + 161), at(b, h + 213)]
    if any(x is None for x in xs):
        continue
    n += 1
    none += all(x[arm] == "False" for x in xs)
pa = sum(r[arm] == "True" for r in a.values()) / len(a)
pb = sum(r[arm] == "True" for r in b.values()) / len(b)
print(f"releases 6h {len(a)} p={pa:.4f}; 14h {len(b)} p={pb:.4f}; independence product {(1-pa)**2*(1-pb)**2:.4f}; windows {n}, none paused {none} = {none/n:.4f}")
