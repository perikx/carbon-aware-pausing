import sys
from pathlib import Path
code, arch, gen = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(code))
import numpy as np
from prognose_archiv import nachspielen as n
d = n.prepare(arch, gen)
truth = d.truths["proxy-ipcc"]
for extra in (0, 1):
    orig = len
    class T(np.ndarray): pass
    t = np.concatenate([truth, [np.nan] * 0])
    res = []
    for w in (6, 12, 24):
        if extra:
            vals = []
            for i in range(len(t) - w + 1):
                f = d.archived.values[i, :w]; y = t[i:i + w]
                if np.isnan(f).any() or np.isnan(y).any(): continue
                from scipy.stats import rankdata
                vals.append(np.corrcoef(rankdata(f), rankdata(y))[0, 1])
            vals = np.array(vals)
            res.append((w, len(vals), round(np.median(vals), 4), round(np.mean(vals), 4), round(np.percentile(vals, 10), 5)))
        else:
            r = n.ranking_quality(d.archived, t, w)
            res.append((w, r["n"], round(r["median"], 4), round(r["mittel"], 4), round(r["p10"], 5)))
    print("mit letztem Fenster" if extra else "Code fix-Branch", res)
