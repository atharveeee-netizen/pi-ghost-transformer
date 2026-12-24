import os
import subprocess
import sys

from v2_fake_runs import write

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def draw(runs, logs, out):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "v2", "make_figures.py"), "--runs", runs, "--logs", logs,
                           "--out", out, "--resamples", "30"], capture_output=True, text=True, cwd=ROOT, timeout=900)


def test_figures_are_drawn_from_runs_and_skipped_when_there_are_none(tmp_path):
    runs = str(tmp_path / "runs")
    for hold in ("a", "b"):
        for seed in range(2):
            for sensor, effect in (("spi", 2.0), ("cam_line", 1.0)):
                write(runs, "G2", "aitex", hold, seed, sensor, effect)
    log = tmp_path / "logs" / "G2" / "r1"
    log.mkdir(parents=True)
    (log / "train.jsonl").write_text('{"step": 0, "loss": 0.7}\n{"step": 100, "loss": 0.4}\n')
    done = draw(runs, str(tmp_path / "logs"), str(tmp_path / "fig"))
    assert done.returncode == 0, done.stderr[-1500:]
    assert all((tmp_path / "fig" / f"{n}.png").exists() for n in ("operating_map", "stage_curve", "training_curve"))
    none = draw(str(tmp_path / "nothing"), str(tmp_path / "nologs"), str(tmp_path / "fig2"))
    assert none.returncode == 0 and none.stdout.count("not run") == 3
    assert not any(f.endswith(".png") for f in os.listdir(tmp_path / "fig2"))
