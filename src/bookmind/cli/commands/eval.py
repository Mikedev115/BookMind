"""`bookmind eval` — the measuring suites, in the same place as the rest of the commands.

Thin on purpose: the suites already exist under `scripts/` and are the ones the project
has measured with. This command finds them from any working directory and forwards the
arguments, so there is one implementation, not two.
"""
import importlib
import sys

SUITES = {
    "retrieval": "scripts.eval_retrieval",
    "parsers": "scripts.eval_parsers",
    "sweep": "scripts.eval_sweep",
}


def run(args) -> int:
    from bookmind.platform import paths

    suite = getattr(args, "suite", None)
    if suite not in SUITES:
        print(f"ไม่รู้จักชุดวัด '{suite}' — ที่มี: {', '.join(SUITES)}")
        return 2

    root = paths.package_root() or paths.home()
    if not (root / "scripts").is_dir():
        print(f"ไม่พบโฟลเดอร์ scripts/ ที่ {root} — ชุดวัดมาพร้อม repo ไม่ใช่แพ็กเกจที่ติดตั้งแยก")
        return 1
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))     # `scripts/` lives at the repository root, not in the package

    module = importlib.import_module(SUITES[suite])
    previous, sys.argv = sys.argv, [f"bookmind eval {suite}", *list(getattr(args, "rest", []) or [])]
    try:
        module.main()
    finally:
        sys.argv = previous
    return 0
