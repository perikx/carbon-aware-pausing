import sys
from pathlib import Path
code, arch, gen = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(code))
import numpy as np
from scipy.stats import rankdata
from prognose_archiv import nachspielen as n
from replay.trace_replay import make_forecast
d = n.prepare(arch, gen)
truth = d.truths["proxy-ipcc"]
def stats(name, seeds, w):
    means, p10s = [], []
    for s in seeds:
        fc = make_forecast(name, truth, s)
        vals = []
        for t in range(len(truth) - w):
            fa = d.archived.values[t, :w]; y = truth[t:t + w]
            if np.isnan(fa).any() or np.isnan(y).any(): continue
            f = fc(np.array([t]), np.arange(t, t + w)[None, :])[0]
            vals.append(np.corrcoef(rankdata(f), rankdata(y))[0, 1])
        vals = np.array(vals); means.append(vals.mean()); p10s.append(np.percentile(vals, 10))
    return round(np.mean(means), 3), round(np.mean(p10s), 3), round(min(means), 3), round(max(means), 3)
for label, seeds in (("3 Seeds", n.SEEDS[:3]), ("10 Seeds", n.SEEDS)):
    for name in n.SYNTHETIC:
        print(label, name, [stats(name, seeds, w) for w in (6, 12, 24)], flush=True)
