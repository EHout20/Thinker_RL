#!/bin/bash
# setup.sh — always use ./venv; install with the SAME interpreter you run with.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Prefer Python 3.10 (Ray wheels). Override: PYTHON_BIN=/path/to/python3.10
if [ -n "${PYTHON_BIN:-}" ]; then
  PY="$PYTHON_BIN"
elif command -v python3.10 >/dev/null 2>&1; then
  PY=python3.10
else
  PY=python3
  echo "WARN: python3.10 not found; using $(command -v python3) — for Ray, install 3.10 and re-run."
fi
echo "Creating venv with: $PY ($($PY --version 2>&1))"

if [ ! -d "thinker_src" ]; then
    git clone https://github.com/stephen-chung-mh/thinker.git thinker_src
fi
rm -rf venv
"$PY" -m venv venv

VENV_PY="./venv/bin/python"
VENV_PIP="./venv/bin/python -m pip"

$VENV_PIP install --upgrade pip wheel Cython
$VENV_PIP install "setuptools<70"
echo "installing dependencies..."
$VENV_PIP install numpy==1.26.4 "grpcio>=1.51.1" "ray>=2.1.0" \
    "gymnasium==0.29.1" "shimmy<2.0" ale-py opencv-python-headless \
    matplotlib GitPython wandb moviepy torch torchvision torchaudio pydantic

cat >> "thinker_src/thinker/config/default_thinker.yaml" <<EOF
self_play_n: 1
env_n: 1
EOF

"$PY" <<'PATCHPY'
import os
path = "thinker_src/thinker/thinker/main.py"
with open(path, 'r') as f:
    c = f.read()
f_start = c.find("self.flags = util.create_flags")
f_end = c.find("if self.flags.parallel:", f_start)
if f_start != -1 and f_end != -1:
    c = c[:f_end] + "self.flags.env_n = env_n\n            if not hasattr(self.flags, 'self_play_n'): self.flags.self_play_n = 1\n            " + c[f_end:]
c = c.replace("data = self.model_buffer.read(beta)",
              "data = self.model_buffer.read(self.model_learner.model_T, self.model_learner.model_B, beta, add_t=self.flags.model_return_n+1)")
target_start = 'idx = np.arange(self.env_n)[real_step_mask.detach().cpu().numpy()]'
target_end = 'def _refresh_wait(self):'
fix = """idx = np.arange(self.env_n)[real_step_mask.detach().cpu().numpy()]
        if self.parallel:
            self.model_buffer.write.remote(ray.put(data), rank=self.rank, idx=idx, priority=None)
        else:
            self.model_buffer.write(data, rank=self.rank, idx=idx, priority=None)
"""
s_idx = c.find(target_start)
e_idx = c.find(target_end)
if s_idx != -1 and e_idx != -1:
    c = c[:s_idx] + fix + "\n    " + c[e_idx:]
with open(path, 'w') as f:
    f.write(c)
PATCHPY

"$PY" <<'PATCHCY'
path = "thinker_src/thinker/thinker/cenv.pyx"
with open(path, 'r') as f:
    c = f.read()
with open(path, 'w') as f:
    f.write(c.replace("dtype=long", "dtype=torch.long"))
PATCHCY

# Upstream setup.py uses packages=["thinker"] and omits thinker.core → ModuleNotFoundError at import.
"$PY" <<'PATCHPKG'
import shutil
from pathlib import Path

base = Path("thinker_src/thinker/thinker")
for sub in ("core", "gym_add"):
    p = base / sub / "__init__.py"
    if not p.exists():
        p.write_text("# packaged subdir\n")

# Ship default YAML inside the thinker package (pip install omits ../config/)
cfg_src = Path("thinker_src/thinker/config")
cfg_dst = base / "config"
cfg_dst.mkdir(parents=True, exist_ok=True)
for name in ("default_thinker.yaml", "default_actor.yaml"):
    s, d = cfg_src / name, cfg_dst / name
    if s.is_file():
        shutil.copy2(s, d)

setup_py = Path("thinker_src/thinker/setup.py")
t = setup_py.read_text()
if 'packages=["thinker"]' in t:
    t = t.replace('packages=["thinker"]', "packages=find_packages()")
if "package_data" not in t and "packages=find_packages()" in t:
    t = t.replace(
        "packages=find_packages(),",
        'packages=find_packages(),\n    package_data={"thinker": ["config/*.yaml"]},',
        1,
    )
setup_py.write_text(t)

util_py = Path("thinker_src/thinker/thinker/util.py")
u = util_py.read_text()
if "_resolve_default_config_path" not in u:
    helper = '''

def _resolve_default_config_path(name):
    """Default YAML: thinker/config/ (pip) or ../config/ (dev checkout)."""
    _here = os.path.dirname(os.path.abspath(__file__))
    for p in (
        os.path.join(_here, "config", name),
        os.path.join(_here, "..", "config", name),
    ):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "Missing default config %r; tried %s/config and %s/../config" % (name, _here, _here)
    )
'''
    u = u.replace(
        "def add_parse(filename, parser=None, prefix=''):",
        helper + "def add_parse(filename, parser=None, prefix=''):",
        1,
    )
    u = u.replace(
        "default_config_path = os.path.join(os.path.dirname(__file__), '..', 'config', n)",
        "default_config_path = _resolve_default_config_path(n)",
    )
    util_py.write_text(u)
PATCHPKG

# gym_sokoban: packages=["gym_sokoban"] omits gym_sokoban.envs → SokobanEnv missing at runtime.
"$PY" <<'PATCHSOK'
from pathlib import Path
p = Path("thinker_src/sokoban/setup.py")
t = p.read_text()
if 'packages=["gym_sokoban"]' in t:
    p.write_text(t.replace('packages=["gym_sokoban"]', "packages=find_packages()"))
PATCHSOK

echo "installing thinker packages (into venv only — use ./venv/bin/pip, never conda pip)..."
# Non-editable: sokoban/thinker setuptools backends often lack PEP 660 build_editable (breaks pip -e in Docker).
$VENV_PY -m pip uninstall -y gym_sokoban 2>/dev/null || true
$VENV_PIP install --no-cache-dir --force-reinstall --no-build-isolation --no-deps ./thinker_src/sokoban
$VENV_PY -c "import gym_sokoban.envs as ge; from pathlib import Path; p=Path(ge.__file__).parent/'surface'/'wall_small.bmp'; assert p.is_file(), ('missing Sokoban assets', p); assert hasattr(ge, 'SokobanEnv'), ge.__file__"
(
  cd thinker_src/thinker
  ../../venv/bin/python setup.py build_ext --inplace
  # Drop stale wheels or you keep the OLD util.py (../config) forever.
  ../../venv/bin/python -m pip uninstall -y thinker 2>/dev/null || true
  ../../venv/bin/python -m pip install --no-cache-dir --force-reinstall \
      --no-build-isolation --no-deps .
)

echo "Verify thinker + default YAML ..."
$VENV_PY -c "import thinker, thinker.util as u, os; print('OK:', thinker.__file__); p=u._resolve_default_config_path('default_thinker.yaml'); assert os.path.isfile(p), p; print('config:', p)"

cat > test_thinker.py <<'TESTEOF'
import thinker
import numpy as np
import torch

if __name__ == "__main__":
    env_n = 16
    env = thinker.make("Sokoban-v0", env_n=env_n, gpu=False)
    s, info = env.reset()
    for _ in range(20):
        a1 = np.random.randint(5, size=env_n)
        a2 = np.random.randint(2, size=env_n)
        s, r, d, td, info = env.step(a1, a2)
    print("Success! Shapes:", s["tree_reps"].shape, s["real_states"].shape)
    env.close()
TESTEOF
echo "---"
echo "Running test_thinker.py with $VENV_PY ..."
$VENV_PY test_thinker.py
