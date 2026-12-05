"""Trainingsschritt von uni_alles.sh mit nachgebautem kubectl: Kalibrierung (mit Rückfall auf
fp32), Referenzlauf, Lauf mit Pausen, Bitvergleich, Marken, Sicherung auf den Stick und
Hochladen der Ergebnisse; Schnelltest am Anfang; Ausschalten nach dem Lauf.
Die Pods laufen als lokale Prozesse auf der CPU (kleines Netz, Fake-Daten).

    python -m unittest discover -s tests_workload -v
"""
from __future__ import annotations

import json
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_resnet_cifar import fake_cifar  # noqa: E402
from test_gpt2_wikitext import fake_data as fake_gpt2  # noqa: E402
import gpt2_daten  # noqa: E402

HARNESS = r'''
set -uo pipefail
STEPS="${1:-echtes_training}"
export BA_NUR_FUNKTIONEN=1
source "$UNI"
REPO="$T/repo"
VENV="$T/venv"
kubectl() { "$FAKE_PYTHON" "$FAKE_KUBECTL" "$@"; }
CTX=test NS=ba-test IMAGE=bild@sha256:abc HOSTLABEL=knoten RUNTIME_CLASS=nvidia
DATEN="$T/daten"
RUN="$HOME/ba-uni-lauf-20261015-120000"
mkdir -p "$RUN"
TRAIN_BATCH=8 TRAIN_WIDTH=4 TRAIN_PRECISION=kaputt TRAIN_MINUTES=1 PAUSES=2 PAUSE_SECONDS=2
USB_ZIEL="$T/stick" ERGEBNIS_PUSH=ja
eval "$STEPS"
FINISHED=0
ende
'''


def umgebung(t: Path) -> dict:
    """Home, Stick, Fake-Daten, Repo mit workload/ und leerem origin unter t."""
    home, repo, stick, origin = t / "home", t / "repo", t / "stick", t / "origin.git"
    for d in (home, stick, t / "daten", t / "venv" / "bin"):
        d.mkdir(parents=True)
    (t / "venv" / "bin" / "python").symlink_to(sys.executable)
    fake_cifar(t / "daten" / "cifar-10-binary.tar.gz")
    shutil.copytree(ROOT / "workload", repo / "workload", ignore=shutil.ignore_patterns("__pycache__"))
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main"]
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    subprocess.run(git + ["init", "-q", str(repo)], check=True)
    subprocess.run(git + ["-C", str(repo), "add", "."], check=True)
    subprocess.run(git + ["-C", str(repo), "commit", "-qm", "code"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(origin)], check=True)
    return {**os.environ, "HOME": str(home), "T": str(t), "UNI": str(ROOT / "uebung" / "uni_alles.sh"),
            "FAKE_PYTHON": sys.executable, "FAKE_KUBECTL": str(ROOT / "tests_workload" / "fake_kubectl.py"),
            "FAKE_KUBE_DIR": str(t / "kube"), "GIT_CONFIG_GLOBAL": str(t / "gitconfig"),
            "OMP_NUM_THREADS": "1"}  # wie im GPU-Image; sonst bremsen sich parallele Läufe aus


class UniTrainingTests(unittest.TestCase):
    def test_unconfirmed_pod_deletion_prevents_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = umgebung(Path(tmp))
            script = r'''
export BA_NUR_FUNKTIONEN=1
source "$UNI"
RUN="$T/run"; NS=test; CTX=test
mkdir -p "$RUN/training"
train_pod() { return 0; }
warte_pod() { return 0; }
kubectl() { case " $* " in *" delete pod "*) return 1;; esac; return 0; }
if train_lauf test 1 train; then exit 9; fi
'''
            done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_rapl_is_released_for_the_background_process_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = umgebung(Path(tmp))
            script = r'''
export BA_NUR_FUNKTIONEN=1
source "$UNI"
run="$T/run"; mkdir -p "$run"; echo 4242 > "$run/pid"
sudo() { echo "$*" > "$T/sudo.txt"; }
rapl_lesbar() { return 0; }
rapl_freigeben "$run"
'''
            done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("lesbar nur für", done.stdout + done.stderr)
            call = (Path(tmp) / "sudo.txt").read_text().split()
            self.assertEqual((call[0], call[2], call[4]), ("bash", "freigeben", "4242"))
            self.assertTrue(call[1].endswith("uebung/messung/rapl_rechte.sh"))

    def test_quick_test_reads_a_fresh_forecast_inside_the_pod(self):
        sys.path.insert(0, str(ROOT / "tests_prognose"))
        from test_carbon import archive  # noqa: E402
        for fresh in (True, False):
            with self.subTest(fresh=fresh), tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                env = umgebung(t)
                shutil.copytree(ROOT / "m1", t / "repo" / "m1", ignore=shutil.ignore_patterns("__pycache__"))
                (t / "forecast").mkdir()
                now = time.time() if fresh else time.time() - 3 * 86400
                archive(t / "forecast", int(now), values=[300] * 30)
                config = t / "policy.json"
                config.write_text(json.dumps(dict(archive=str(t / "forecast"), slot_seconds=3600, step_seconds=.01,
                    work_kwh=.4, idle_kwh=.02, transition_kwh=.001, transition_seconds=300,
                    uncertainty_g_per_kwh=30)))
                env.update(CARBON_POLICY=str(config), CARBON_BUDGET_SECONDS="43200")
                script = r'''
export BA_NUR_FUNKTIONEN=1
source "$UNI"
REPO="$T/repo"; VENV="$T/venv"; RUN="$T/run"; mkdir -p "$RUN/training/schnelltest"
kubectl() { "$FAKE_PYTHON" "$FAKE_KUBECTL" "$@"; }
CTX=test NS=ba-test IMAGE=bild@sha256:abc HOSTLABEL=knoten RUNTIME_CLASS=nvidia
forecast_schnelltest
'''
                done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)
                result = t / "run" / "training" / "schnelltest" / "forecast.json"
                if fresh:
                    self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                    self.assertIn("Forecast ok: 11 Slots", done.stdout)
                    self.assertEqual(json.loads(result.read_text())["slots"], 11)
                else:
                    self.assertNotEqual(done.returncode, 0)
                    self.assertIn("kein gültiger Forecast", done.stderr)
                    self.assertFalse(result.exists())

    def test_forecast_runner_with_real_cpu_checkpoint_and_injected_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            env = umgebung(t)
            shutil.copytree(ROOT / "m1", t / "repo" / "m1", ignore=shutil.ignore_patterns("__pycache__"))
            archive = t / "forecast"
            (archive / "manifest").mkdir(parents=True)
            raw = b'{"test_forecast": true}'
            digest = hashlib.sha256(raw).hexdigest()
            snapshot = archive / "snapshot.json.gz"
            snapshot.write_bytes(gzip.compress(raw))
            env["FAKE_FORECAST"] = json.dumps({"file": snapshot.name, "sha256": digest})
            config = t / "policy.json"
            config.write_text(json.dumps(dict(archive=str(archive), slot_seconds=60, step_seconds=.001,
                work_kwh=.1, idle_kwh=0, transition_kwh=.001, transition_seconds=0, uncertainty_g_per_kwh=0)))
            # Inject clock-independent decisions only in the test subprocess. Pods,
            # training, checkpoint publication, shell wait and resume remain real.
            shim = t / "python-shim"
            shim.write_text("#!" + sys.executable + "\n" + '''
import json, os, pathlib, runpy, sys, time
sys.argv = sys.argv[1:]
sys.path.insert(0, str(pathlib.Path(sys.argv[0]).parent))
if "--carbon-policy" in sys.argv:
    import carbon_control as c
    original = c.start
    def start(args, log):
        control = original(args, log)
        control[2]["next_check"] = 0
        return control
    c.start = start
    c.plan = lambda *a, starting=False, **kw: {"action": "run" if starting else "pause",
        "resume_at": time.time() + 2, "forecast": json.loads(os.environ["FAKE_FORECAST"])}
runpy.run_path(sys.argv[0], run_name="__main__")
''')
            shim.chmod(0o755)
            env.update(FAKE_PYTHON=str(shim), CARBON_POLICY=str(config), CARBON_BUDGET_SECONDS="43200")
            steps = r'''TRAIN_PRECISION=fp32
mkdir -p "$RUN/training"
echo '{"schritte":9}' > "$RUN/training/plan.json"
mapfile -t common < <(train_args referenz train-ref)
train_lauf train-ref 120 "${common[@]}" --steps 9 || exit 1
forecast_training 9 .001 start-only
train_vergleich train-start-vergleich . start-only vergleich-start-only.json || exit 2
# Both arms must keep the same validated calibration if the source file changes.
echo '{"invalid": true}' > "$CARBON_POLICY"
forecast_training 9 .001
train_vergleich train-vergleich . || exit 3
# A failed comparison must propagate even when it wrote a JSON result.
"$VENV/bin/python" - "$RUN/training/start-only/events.jsonl" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
row = next(json.loads(l) for l in p.read_text().splitlines() if json.loads(l)["event"] == "losses")
with p.open("a") as f:
    f.write(json.dumps(row) + "\n")
PY
if train_vergleich train-bad-vergleich . start-only vergleich-bad.json; then exit 4; fi
# In the long run a mismatch is recorded, later arms and measurements still run.
ABWEICHUNG=
bitvergleich train-bad2-vergleich start-only vergleich-bad2.json || exit 5
[ "$ABWEICHUNG" = start-only ] || exit 6
bitvergleich train-vergleich2 pausiert vergleich2.json || exit 7
[ "$ABWEICHUNG" = start-only ] || exit 8
'''
            done = subprocess.run(["bash", "-c", HARNESS, "harness", steps], env=env,
                                  capture_output=True, text=True, timeout=180)
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            training = t / "home" / "ba-uni-lauf-20261015-120000" / "training"
            self.assertTrue(json.loads((training / "vergleich.json").read_text())["identisch"])
            state = json.loads((training / "pausiert" / "carbon-state.json").read_text())
            self.assertEqual(state["pause"]["step"], 1)
            plan = json.loads((training / "plan.json").read_text())
            self.assertEqual((plan["pausen_max"], plan["pausen"]), (1, 1))
            start_only = json.loads((training / "start-only/carbon-state.json").read_text())
            self.assertEqual(start_only["contract"]["mode"], "start-only")
            self.assertEqual(start_only["contract"]["policy"], state["contract"]["policy"])
            self.assertNotIn("pause", start_only)
            self.assertEqual(len(start_only["decisions"]), 1)
            self.assertTrue(json.loads((training / "vergleich-start-only.json").read_text())["identisch"])
            self.assertFalse(json.loads((training / "vergleich-bad.json").read_text())["identisch"])
            for name in ("start-only", "d-vorsichtig"):
                arm = plan["arme"][name]
                self.assertAlmostEqual(arm["deadline"] - arm["freigabe"], 43200)
            self.assertLess(plan["arme"]["start-only"]["freigabe"], plan["arme"]["d-vorsichtig"]["freigabe"])
            self.assertEqual(plan["arme"]["start-only"]["pausen"], 0)
            self.assertEqual((training / "forecasts" / (digest + ".json.gz")).read_bytes(), snapshot.read_bytes())
            commands = []
            for k in range(2):
                pod = json.loads((t / "kube" / f"train-p{k}.json").read_text())
                container = pod["spec"]["containers"][0]
                mounts = {m["mountPath"]: m["readOnly"] for m in container["volumeMounts"]}
                self.assertTrue(mounts["/m1"] and mounts["/forecast"])
                commands.append(container["command"])
            self.assertEqual([c[c.index("--carbon-deadline") + 1] for c in commands],
                             [str(state["contract"]["deadline"])] * 2)
            self.assertIn("--resume", commands[1])
            self.assertNotIn("--stop-at", commands[0])

    def test_long_comparison_defaults_validation_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            script = t / "uni_vergleich.sh"
            shutil.copyfile(ROOT / "uebung/uni_vergleich.sh", script)
            (t / "uni_alles.sh").write_text('echo "START:${TRAIN_MINUTES:-}:${CARBON_BUDGET_SECONDS:-}:${ECHTES_TRAINING:-}:$*"\n')
            config = t / "policy.json"
            config.write_text("{}")
            base = {k: v for k, v in os.environ.items()
                    if k not in ("CARBON_POLICY", "CARBON_BUDGET_SECONDS", "TRAIN_MINUTES", "ECHTES_TRAINING")}
            def run(changes=None, *args):
                return subprocess.run(["bash", str(script), *args], env=base | (changes or {}),
                                      capture_output=True, text=True, timeout=10)
            self.assertNotEqual(run().returncode, 0)
            self.assertIn("CARBON_POLICY", run().stderr)
            valid = {"CARBON_POLICY": str(config)}
            self.assertIn("START:360:43200:ja:", run(valid).stdout)
            for changes in ({"TRAIN_MINUTES": "0"}, {"TRAIN_MINUTES": "text"},
                            {"CARBON_BUDGET_SECONDS": "NaN"}, {"CARBON_BUDGET_SECONDS": "86400"},
                            {"CARBON_BUDGET_SECONDS": "100"}):
                with self.subTest(changes=changes):
                    result = run(valid | changes)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("START:", result.stdout)
            self.assertIn("START:60:14400:ja:", run(valid | {"TRAIN_MINUTES": "60",
                                                            "CARBON_BUDGET_SECONDS": "14400"}).stdout)
            self.assertIn("--stopp", run({}, "--stopp").stdout)

    def test_invalid_forecast_calibration_stops_before_long_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            env = umgebung(t)
            shutil.copytree(ROOT / "m1", t / "repo/m1", ignore=shutil.ignore_patterns("__pycache__"))
            archive = t / "forecast"
            (archive / "manifest").mkdir(parents=True)
            config = t / "policy.json"
            config.write_text(json.dumps(dict(archive=str(archive), slot_seconds=60, step_seconds=.001,
                work_kwh=-1, idle_kwh=0, transition_kwh=.001, transition_seconds=0, uncertainty_g_per_kwh=0)))
            env.update(CARBON_POLICY=str(config), CARBON_BUDGET_SECONDS="43200")
            script = r'''
TRAIN_PRECISION=fp32
train_lauf() {
  if [ "$1" != train-kalibrierung ]; then touch "$T/reference-started"; return 1; fi
  mkdir -p "$RUN/training/kalibrierung"
  echo '{"event":"finished","step":400,"train_seconds":0.399}' > "$RUN/training/kalibrierung/events.jsonl"
}
echtes_training
'''
            done = subprocess.run(["bash", "-c", HARNESS, "harness", script], env=env,
                                  capture_output=True, text=True, timeout=30)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("invalid carbon policy", done.stderr)
            self.assertFalse((t / "reference-started").exists())

    def test_training_step_backup_and_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            home, repo, stick, origin = t / "home", t / "repo", t / "stick", t / "origin.git"
            env = umgebung(t)
            done = subprocess.run(["bash", "-c", HARNESS], env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])

            run = home / "ba-uni-lauf-20261015-120000"
            vergleich = json.loads((run / "training" / "vergleich.json").read_text())
            self.assertTrue(vergleich["identisch"], vergleich)
            plan = json.loads((run / "training" / "plan.json").read_text())
            steps = plan["schritte"]
            self.assertEqual(steps, max(400, round(60 / plan["schritt_s"] / 100) * 100))
            marks = [json.loads(line)["mark"] for line in (run / "marks.jsonl").read_text().splitlines()]
            # Erste Kalibrierung scheitert an der Präzision "kaputt", die zweite läuft mit fp32.
            self.assertTrue((run / "training" / "train-kalibrierung-fehlgeschlagen.log").exists())
            self.assertEqual(marks, ["train_kalibrierung_create", "train_kalibrierung_create", "train_ref_create",
                                     "train_p0_create", "train_p1_create", "train_p2_create"])
            events = [json.loads(line) for line in (run / "training" / "pausiert" / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["event"], "start")
            self.assertIn("fp32", json.loads((t / "kube" / "train-p0.json").read_text())["spec"]["containers"][0]["command"])
            stops = [e["step"] for e in events if e["event"] == "checkpoint_committed"]
            self.assertEqual(stops, [steps // 3, 2 * steps // 3])
            exits = {e["label"]: e["utc"] for e in events if e["event"] == "exit"}
            starts = {e["label"]: e["process_start"] for e in events if e["event"] == "start"}
            self.assertGreaterEqual(starts["train-p1"] - exits["train-p0"], 2)  # Pause ab Prozessende
            self.assertEqual(list(run.rglob("*.pt")), [])
            self.assertIn("final.pt", (run / "training" / "pruefsummen.txt").read_text())

            pod = json.loads((t / "kube" / "train-ref.json").read_text())
            spec = pod["spec"]
            self.assertEqual(spec["containers"][0]["resources"]["limits"],
                             {"cpu": "2", "memory": "8Gi", "nvidia.com/gpu": "1"})
            self.assertEqual(spec["runtimeClassName"], "nvidia")
            mounts = {m["mountPath"]: m["readOnly"] for m in spec["containers"][0]["volumeMounts"]}
            self.assertEqual(mounts, {"/workload": True, "/data/cifar-10-binary.tar.gz": True, "/out": False})
            kinds = sorted(v["hostPath"]["type"] for v in spec["volumes"])
            self.assertEqual(kinds, ["Directory", "Directory", "File"])
            vergleich_pod = json.loads((t / "kube" / "train-vergleich.json").read_text())
            self.assertNotIn("nvidia.com/gpu", vergleich_pod["spec"]["containers"][0]["resources"]["limits"])

            archive = home / "ba-uni-ergebnis-20261015-120000.tar.gz"
            self.assertTrue(archive.exists())
            self.assertEqual((stick / "ba-ergebnisse" / archive.name).read_bytes(), archive.read_bytes())
            self.assertFalse((stick / "ba-ergebnisse" / "ba-uni-lauf-20261015-120000-zwischenstand.tar.gz").exists())
            with tarfile.open(archive) as tar:
                self.assertIn("ba-uni-lauf-20261015-120000/training/vergleich.json", tar.getnames())

            branch = "ergebnisse/ba-uni-lauf-20261015-120000"
            files = subprocess.run(["git", "-C", str(origin), "ls-tree", "--name-only", branch],
                                   capture_output=True, text=True, check=True).stdout.split()
            self.assertEqual(sorted(files), ["STATUS", archive.name])
            parents = subprocess.run(["git", "-C", str(origin), "rev-list", "--parents", "-n1", branch],
                                     capture_output=True, text=True, check=True).stdout.split()
            self.assertEqual(len(parents), 1)  # eigener Commit ohne Vorgänger
            helper = subprocess.run(["git", "-C", str(repo), "config", "credential.helper"],
                                    capture_output=True, text=True)
            self.assertEqual(helper.stdout, "")


    def test_schnelltest_with_fp32_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            env = umgebung(t)
            # Schnelltest, danach echtes Training: es muss die beim Schnelltest gewählte Präzision erben.
            done = subprocess.run(["bash", "-c", HARNESS, "harness", "schnelltest; echo PRAEZISION=$TRAIN_PRECISION"],
                                  env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            self.assertIn("Schnelltest bestanden", done.stdout)
            self.assertIn("PRAEZISION=fp32", done.stdout)
            training = t / "home" / "ba-uni-lauf-20261015-120000" / "training"
            self.assertTrue(json.loads((training / "schnelltest" / "vergleich.json").read_text())["identisch"])
            self.assertTrue((training / "schnelltest-kaputt-fehlgeschlagen" / "train-schnell-ref.log").exists())
            stops = [json.loads(line)["step"] for line in
                     (training / "schnelltest" / "pausiert" / "events.jsonl").read_text().splitlines()
                     if json.loads(line)["event"] == "checkpoint_committed"]
            self.assertEqual(stops, [30])
            self.assertEqual(list(training.rglob("*.pt")), [])


GPT2_HARNESS = HARNESS.replace("TRAIN_BATCH=8 TRAIN_WIDTH=4 TRAIN_PRECISION=kaputt",
                               "WORKLOAD=gpt2 TRAIN_BATCH=2 TRAIN_PRECISION=fp32")
assert GPT2_HARNESS != HARNESS


def gpt2_umgebung(t: Path) -> dict:
    """Wie umgebung, dazu winzige GPT-2-Gewichte und Tokendateien mit Prüfsummen unter daten/gpt2."""
    env = umgebung(t)
    fake_gpt2(t / "daten" / "gpt2", train=16 * 40 + 1, test=16 * 4 + 1)
    gpt2_daten.write_sums(t / "daten" / "gpt2")
    return env


class Gpt2UniTests(unittest.TestCase):
    def test_gpt2_quick_test_and_training_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            env = gpt2_umgebung(t)
            done = subprocess.run(["bash", "-c", GPT2_HARNESS, "harness", "schnelltest; echtes_training"],
                                  env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            self.assertIn("Schnelltest bestanden", done.stdout)
            self.assertIn("Perplexity der vortrainierten Gewichte auf dem Testteil:", done.stdout)

            run = t / "home" / "ba-uni-lauf-20261015-120000"
            vergleich = json.loads((run / "training" / "vergleich.json").read_text())
            self.assertTrue(vergleich["identisch"], vergleich)
            self.assertEqual(vergleich["zufallsgenerator_verschieden"], [])  # der Vergleich des GPT-2-Jobs lief
            self.assertTrue(json.loads((run / "training" / "schnelltest" / "vergleich.json").read_text())["identisch"])
            steps = json.loads((run / "training" / "plan.json").read_text())["schritte"]
            events = [json.loads(line) for line in (run / "training" / "pausiert" / "events.jsonl").read_text().splitlines()]
            self.assertEqual([e["step"] for e in events if e["event"] == "checkpoint_committed"],
                             [steps // 3, 2 * steps // 3])
            init = next(e for e in events if e["event"] == "initialized")
            self.assertEqual(init["config"]["workload"], "GPT-2 small, WikiText-103")
            self.assertEqual(init["config"]["batch"], 2)
            self.assertEqual(list(run.rglob("*.pt")), [])

            spec = json.loads((t / "kube" / "train-ref.json").read_text())["spec"]
            container = spec["containers"][0]
            self.assertEqual(container["command"][:5],
                             ["python", "/workload/gpt2_wikitext.py", "train", "--data", "/data/gpt2"])
            self.assertNotIn("--width", container["command"])
            self.assertEqual(container["resources"]["limits"], {"cpu": "2", "memory": "12Gi", "nvidia.com/gpu": "1"})
            mounts = {m["mountPath"]: m["readOnly"] for m in container["volumeMounts"]}
            self.assertEqual(mounts, {"/workload": True, "/data/gpt2": True, "/out": False})
            vergleich_pod = json.loads((t / "kube" / "train-vergleich.json").read_text())["spec"]["containers"][0]
            self.assertEqual(vergleich_pod["command"][:3], ["python", "/workload/gpt2_wikitext.py", "compare"])
            self.assertNotIn("nvidia.com/gpu", vergleich_pod["resources"]["limits"])

            # Die Auswertung liest den GPT-2-Lauf wie den ResNet-Lauf.
            sys.path.insert(0, str(ROOT / "uebung" / "messung"))
            import training_auswerten
            (run / "samples.jsonl").write_text(json.dumps({"type": "header", "interval_s": 0.2, "gpus": ["GPU-1"]}) + "\n")
            result = training_auswerten.analyse(run)
            self.assertEqual(len(result["pausen"]), 2)
            self.assertIn("(GPT-2 small, WikiText-103)", "\n".join(training_auswerten.markdown(result)))

    def test_gpt2_quick_test_stops_when_weights_and_tokens_do_not_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            env = {**gpt2_umgebung(t), "GPT2_PPL_MAX": "5"}  # das Fake-Netz liegt bei rund 80
            done = subprocess.run(["bash", "-c", GPT2_HARNESS, "harness", "schnelltest"],
                                  env=env, capture_output=True, text=True, timeout=600)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("passen nicht zusammen", done.stderr)
            self.assertNotIn("Schnelltest bestanden", done.stdout)

    def test_gpt2_data_comes_from_the_data_branch_in_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            env = umgebung(t)
            quelle, teile = t / "quelle", t / "datenrepo"
            fake_gpt2(quelle)
            gpt2_daten.write_sums(quelle)
            (quelle / "MANIFEST.json").write_text("{}\n")
            gpt2_daten.teilen(quelle, teile, part_bytes=20_000)
            self.assertGreater(len(list(teile.glob("gpt2-124M.safetensors.part*"))), 2)
            git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main"]
            subprocess.run(git + ["init", "-q", str(teile)], check=True)
            subprocess.run(git + ["-C", str(teile), "add", "."], check=True)
            subprocess.run(git + ["-C", str(teile), "commit", "-qm", "daten"], check=True)
            subprocess.run(["git", "-C", str(teile), "push", "-q", str(t / "origin.git"), "HEAD:refs/heads/daten-gpt2"],
                           check=True)
            script = r'''
export BA_NUR_FUNKTIONEN=1
source "$UNI"
REPO="$T/repo"; DATEN="$T/leer"
gpt2_daten_ok && exit 2
gpt2_daten_bereit || exit 3
gpt2_daten_ok || exit 4
[ -d "$DATEN/gpt2-teile" ] && exit 5
echo kaputt >> "$DATEN/gpt2/wikitext103-test.u16"
gpt2_daten_ok && exit 6
gpt2_daten_bereit || exit 7
GPT2_BRANCH=gibt-es-nicht; rm "$DATEN/gpt2/SHA256SUMS"
gpt2_daten_bereit && exit 8
exit 0
'''
            done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])
            for name in gpt2_daten.FILES.values():
                self.assertEqual((t / "leer" / "gpt2" / name).read_bytes(), (quelle / name).read_bytes())
            self.assertIn("gh auth login", done.stderr)

    def test_gpt2_forecast_arms_pause_by_decision_and_stay_bit_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            env = gpt2_umgebung(t)
            shutil.copytree(ROOT / "m1", t / "repo" / "m1", ignore=shutil.ignore_patterns("__pycache__"))
            archive = t / "forecast"
            (archive / "manifest").mkdir(parents=True)
            raw = b'{"test_forecast": true}'
            digest = hashlib.sha256(raw).hexdigest()
            (archive / "snapshot.json.gz").write_bytes(gzip.compress(raw))
            env["FAKE_FORECAST"] = json.dumps({"file": "snapshot.json.gz", "sha256": digest})
            config = t / "policy.json"
            config.write_text(json.dumps(dict(archive=str(archive), slot_seconds=60, step_seconds=.001,
                work_kwh=.1, idle_kwh=0, transition_kwh=.001, transition_seconds=0, uncertainty_g_per_kwh=0)))
            # Wie im ResNet-Test: nur die Entscheidung ist vorgegeben, Pods, Training,
            # Checkpoint, Warten und Fortsetzen sind echt.
            shim = t / "python-shim"
            shim.write_text("#!" + sys.executable + "\n" + '''
import json, os, pathlib, runpy, sys, time
sys.argv = sys.argv[1:]
sys.path.insert(0, str(pathlib.Path(sys.argv[0]).parent))
if "--carbon-policy" in sys.argv:
    import carbon_control as c
    original = c.start
    def start(args, log):
        control = original(args, log)
        control[2]["next_check"] = 0
        return control
    c.start = start
    c.plan = lambda *a, starting=False, **kw: {"action": "run" if starting else "pause",
        "resume_at": time.time() + 2, "forecast": json.loads(os.environ["FAKE_FORECAST"])}
runpy.run_path(sys.argv[0], run_name="__main__")
''')
            shim.chmod(0o755)
            env.update(FAKE_PYTHON=str(shim), CARBON_POLICY=str(config), CARBON_BUDGET_SECONDS="43200")
            steps = r'''mkdir -p "$RUN/training"
echo '{"schritte":9}' > "$RUN/training/plan.json"
mapfile -t common < <(train_args referenz train-ref)
train_lauf train-ref 120 "${common[@]}" --steps 9 || exit 1
forecast_training 9 .001 start-only
train_vergleich train-start-vergleich . start-only vergleich-start-only.json || exit 2
forecast_training 9 .001
train_vergleich train-vergleich . || exit 3
'''
            done = subprocess.run(["bash", "-c", GPT2_HARNESS, "harness", steps], env=env,
                                  capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            training = t / "home" / "ba-uni-lauf-20261015-120000" / "training"
            vergleich = json.loads((training / "vergleich.json").read_text())
            self.assertTrue(vergleich["identisch"], vergleich)
            self.assertEqual(vergleich["zufallsgenerator_verschieden"], [])
            self.assertTrue(json.loads((training / "vergleich-start-only.json").read_text())["identisch"])
            state = json.loads((training / "pausiert" / "carbon-state.json").read_text())
            self.assertEqual(state["pause"]["step"], 1)
            plan = json.loads((training / "plan.json").read_text())
            self.assertEqual((plan["pausen_max"], plan["pausen"], plan["arme"]["start-only"]["pausen"]), (1, 1, 0))
            commands = [json.loads((t / "kube" / f"train-p{k}.json").read_text())["spec"]["containers"][0]
                        for k in range(2)]
            self.assertEqual(commands[0]["command"][:3], ["python", "/workload/gpt2_wikitext.py", "train"])
            self.assertIn("--resume", commands[1]["command"])
            mounts = {m["mountPath"]: m["readOnly"] for m in commands[1]["volumeMounts"]}
            self.assertTrue(mounts["/m1"] and mounts["/forecast"] and mounts["/data/gpt2"])

    def test_gpt2_wrapper_sets_defaults_and_rejects_forecast_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            uebung = t / "uebung"
            uebung.mkdir()
            shutil.copy(ROOT / "uebung" / "uni_gpt2.sh", uebung)
            (uebung / "uni_alles.sh").write_text(
                'echo "$WORKLOAD $ECHTES_TRAINING $TRAIN_MINUTES $PAUSES $PAUSE_SECONDS $SERIES $RAPL ${1:-}"\n')
            env = {k: v for k, v in os.environ.items() if k not in ("TRAIN_MINUTES", "PAUSES", "SERIES", "CARBON_POLICY")}
            run = lambda extra, *args: subprocess.run(["bash", str(uebung / "uni_gpt2.sh"), *args],
                                                      env={**env, **extra}, capture_output=True, text=True)
            self.assertEqual(run({}).stdout.strip(), "gpt2 ja 60 3 600 0 ja")
            self.assertEqual(run({"TRAIN_MINUTES": "90", "SERIES": "1"}).stdout.strip(), "gpt2 ja 90 3 600 1 ja")
            self.assertTrue(run({}, "--stopp").stdout.strip().endswith("--stopp"))
            for extra in ({"CARBON_POLICY": "/x.json"}, {"PAUSES": "0"}, {"TRAIN_MINUTES": "abc"}):
                self.assertNotEqual(run(extra).returncode, 0, extra)


class FolgelaufTests(unittest.TestCase):
    def test_second_run_starts_after_the_first_one_ended_and_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            home, run = t / "home", t / "home" / "ba-uni-lauf-1"
            run.mkdir(parents=True)
            erster = subprocess.Popen(["sleep", "3"])
            try:
                (run / "pid").write_text(str(erster.pid))
                (home / "ba-uni-lauf-aktiv").symlink_to(run)
                env = {**os.environ, "HOME": str(home), "ABKUEHLEN": "1"}
                skript = str(ROOT / "uebung" / "uni_danach.sh")
                befehl = ["MARKE=zweiter", "bash", "-c", 'echo "$MARKE $BESTAETIGT $(date +%s.%N)" > "$HOME/gestartet"']
                done = subprocess.run(["bash", skript, *befehl], env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn("Wartet auf das Ende von ba-uni-lauf-1", done.stdout)
                again = subprocess.run(["bash", skript, *befehl], env=env, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(again.returncode, 0)
                self.assertIn("wartet schon", again.stderr)
                time.sleep(1.5)
                self.assertFalse((home / "gestartet").exists())      # der erste Lauf lebt noch
                erster.wait()
                ende = time.time()
                for _ in range(400):
                    if (home / "gestartet").exists() and (home / "gestartet").read_text().strip():
                        break
                    time.sleep(0.1)
                marke, bestaetigt, start = (home / "gestartet").read_text().split()
                self.assertEqual((marke, bestaetigt), ("zweiter", "1"))
                self.assertGreaterEqual(float(start), ende + 0.9)    # Abkühlpause eingehalten
                self.assertIn("Starte den Folgelauf", (home / "ba-danach.log").read_text())
            finally:
                erster.kill()

            # Abbrechen, solange gewartet wird: der zweite Lauf startet nie.
            zweiter = subprocess.Popen(["sleep", "30"])
            try:
                (run / "pid").write_text(str(zweiter.pid))
                (home / "gestartet").unlink()
                subprocess.run(["bash", skript, *befehl], env=env, capture_output=True, text=True, timeout=30)
                stop = subprocess.run(["bash", skript, "--stopp"], env=env, capture_output=True, text=True, timeout=30)
                self.assertIn("abgebrochen", stop.stdout)
            finally:
                zweiter.kill()
                zweiter.wait()
            time.sleep(2.5)
            self.assertFalse((home / "gestartet").exists())
            self.assertNotEqual(subprocess.run(["bash", skript], env=env, capture_output=True).returncode, 0)


class HerunterfahrenTests(unittest.TestCase):
    SKRIPT = ROOT / "uebung" / "herunterfahren_wenn_fertig.sh"

    def lauf(self, tmp: Path, kein: bool) -> Path:
        run, fake = tmp / "lauf", tmp / "bin"
        run.mkdir()
        fake.mkdir()
        (fake / "systemctl").write_text(f"#!/bin/sh\necho \"$@\" > {tmp}/aus\n")
        (fake / "systemctl").chmod(0o755)
        lauf = subprocess.Popen(["sleep", "1"])
        threading.Thread(target=lauf.wait).start()  # sonst bleibt ein Zombie, und kill -0 sieht ihn als lebend
        (run / "pid").write_text(str(lauf.pid))
        (run / "STATUS").write_text("FERTIG\n")
        if kein:
            (run / "kein-herunterfahren").touch()
        env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}
        start = time.monotonic()
        waechter = subprocess.run(["bash", str(self.SKRIPT), str(run), "0"], env=env,
                                  capture_output=True, text=True, timeout=60)
        self.assertEqual(waechter.returncode, 0, waechter.stdout + waechter.stderr)
        self.assertGreaterEqual(time.monotonic() - start, 0.5)  # hat auf das Laufende gewartet
        return tmp / "aus"

    def test_powers_off_after_run_ends(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.lauf(Path(tmp), kein=False).read_text().split(), ["poweroff", "-i"])

    def test_stays_on_when_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(self.lauf(Path(tmp), kein=True).exists())


if __name__ == "__main__":
    unittest.main()
