import sys
from pathlib import Path

code, arch, gen = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(code))
import numpy as np
from scipy.stats import rankdata

from prognose_archiv import nachspielen as n

d = n.prepare(arch, gen)
truth = d.truths["proxy-ipcc"]


def all_windows(w):
    vals = []
    for i in range(len(truth) - w + 1):
        f = d.archived.values[i, :w]
        y = truth[i:i + w]
        if np.isnan(f).any() or np.isnan(y).any():
            continue
        vals.append(np.corrcoef(rankdata(f), rankdata(y))[0, 1])
    vals = np.array(vals)
    return w, len(vals), round(float(np.median(vals)), 4), round(float(np.mean(vals)), 4), \
        round(float(np.percentile(vals, 10)), 5)


def as_in_code(w):
    r = n.ranking_quality(d.archived, truth, w)
    return w, r["n"], round(r["median"], 4), round(r["mittel"], 4), round(r["p10"], 5)


print("ranking_quality (window, n, median, mean, p10):", [as_in_code(w) for w in (6, 12, 24)])
print("including the last window:", [all_windows(w) for w in (6, 12, 24)])
