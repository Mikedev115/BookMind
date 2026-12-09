"""Where BookMind keeps its data — one answer for every layer.

`BOOKMIND_HOME` decides it, in this order:

1. the environment variable, when set (a data folder on another disk, or a test);
2. the nearest folder with a `pyproject.toml`, walking up from the current
   directory — running `bookmind index` from anywhere inside the repository
   still finds the same library;
3. the repository the package itself sits in (`<root>/src/bookmind` → `<root>`),
   so a run from an unrelated folder (a systemd unit, a task scheduler) lands
   on the real library instead of creating an empty one under `$HOME`.

Measured failure this prevents: `BASE_DIR` used to be `dirname(config.py)`, so
moving the module into `src/bookmind/` silently re-pointed every path at
`src/bookmind/data` — a fresh, empty library with no error anywhere.
"""
import os
from pathlib import Path

_DATA = "data"
_STORAGE = "storage"


def _from_cwd() -> Path | None:
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    return None


def _from_package() -> Path | None:
    # .../<root>/src/bookmind/platform/paths.py -> parents[3] is <root>
    root = Path(__file__).resolve().parents[3]
    return root if (root / "pyproject.toml").is_file() else None


def package_root() -> Path | None:
    """The repository this package was installed from (None for a wheel install).
    `scripts/` lives there, and it does not move with BOOKMIND_HOME."""
    root = Path(__file__).resolve().parents[3]
    return root if (root / "pyproject.toml").is_file() else None


def home() -> Path:
    env = os.environ.get("BOOKMIND_HOME", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    found = _from_cwd() or _from_package()
    if found is None:
        raise RuntimeError(
            "หาโฟลเดอร์ข้อมูลของ BookMind ไม่เจอ — ตั้ง BOOKMIND_HOME ให้ชี้ที่โฟลเดอร์โปรเจกต์"
        )
    return found


def data_dir() -> Path:
    return home() / _DATA


def storage_dir() -> Path:
    return home() / _STORAGE
