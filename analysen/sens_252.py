import json
import sys
import tempfile
from pathlib import Path

code, archive_root, ec_dir, laeufe_json, out = (Path(p) for p in sys.argv[1:6])
sys.path.insert(0, str(code))
from m1 import carbon  # noqa: E402
from prognose_archiv import nachspielen as n  # noqa: E402

KJ = (2.27, 2.52, 2.58)
items = json.loads(laeufe_json.read_text(encoding="utf-8"))["gegenrechnung"]
result = {"laeufe": [], "trockenlauf": {}}

with tempfile.TemporaryDirectory() as tmp:
    em = Path(tmp) / "archiv"
    n._em_only_archive(archive_root, em)
    for item in items:
        if abs(item["policy"]["transition_kwh"] - 0.0007) > 1e-12:
            continue
        steps = round(sum(b - a for a, b in item["segmente"]) / item["policy"]["step_seconds"])
        row = {"lauf": item["lauf"], "arm": item["arm"], "variante": item["variante"]}
        for kj in KJ:
            pol = carbon.Policy(**{**item["policy"], "transition_kwh": kj / 3600, "archive": str(em)})
            sim = n.simulate(pol, release=item["freigabe"], deadline=item["frist"], steps=steps, mode=item["modus"])
            row[f"{kj}"] = {"warten_h": round((sim["start_at"] - item["freigabe"]) / 3600, 3),
                            "pause": sim["pause"] is not None, "frist": sim["deadline_met"],
                            "grund": sim["decisions"][0].get("reason")}
        result["laeufe"].append(row)
        print(json.dumps(row), flush=True)

    data = n.prepare(archive_root, ec_dir)
    base = data.base.timestamp()
    hours = len(data.truths["proxy-ipcc"])
    setup = next(s for s in n.DRY_RUNS if s.name.startswith("14h-22h"))
    steps = round(setup.work_h * 3600)
    decisions = {}
    for kj in KJ:
        pol = carbon.Policy(archive=str(em), step_seconds=1.0, **{**setup.policy, "transition_kwh": kj / 3600})
        rows = []
        release = base + n.HOUR_S + 30 * 60
        while release + setup.budget_h * 3600 <= base + hours * n.HOUR_S:
            deadline = release + setup.budget_h * 3600
            r = []
            for arm, used, mode in (("start-only", pol, "start-only"), ("d-vorsichtig", pol, "d-vorsichtig"),
                                    ("joint-start", n.replace(pol, joint_start=True), "d-vorsichtig")):
                sim = n.simulate(used, release=release, deadline=deadline, steps=steps, mode=mode)
                r.append((arm, sim["start_at"], sim["pause"]["at"] if sim["pause"] else None,
                          sim["pause"]["resume_at"] if sim["pause"] else None))
            rows.append(r)
            release += n.HOUR_S
        decisions[kj] = rows
    ref = decisions[2.52]
    for kj in KJ:
        per_arm = {}
        for i, arm in enumerate(("start-only", "d-vorsichtig", "joint-start")):
            changed = sum(a[i] != b[i] for a, b in zip(decisions[kj], ref))
            paused = sum(a[i][2] is not None for a in decisions[kj])
            per_arm[arm] = {"freigaben": len(ref), "anders_als_2.52": changed, "mit_pause": paused}
        result["trockenlauf"][str(kj)] = per_arm
        print(kj, json.dumps(per_arm), flush=True)

out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
