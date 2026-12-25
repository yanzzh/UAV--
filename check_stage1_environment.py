"""Check whether the stage-1 routing environment is ready to run.

This script deliberately does not install packages or modify project files.
It reports missing dependencies and performs lightweight imports when possible.
"""

from __future__ import annotations

import importlib
import sys


REQUIRED = {
    "numpy": "numpy",
    "networkx": "networkx",
    "matplotlib": "matplotlib",
    "tensorboard": "tensorboard",
    "tabulate": "tabulate",
    "torch": "torch",
}


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    missing = []
    for label, module_name in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"[ OK ] {label}: {version}")
        except Exception as exc:  # import errors can also come from broken installs
            missing.append(label)
            print(f"[FAIL] {label}: {exc}")

    if missing:
        print("\nStage-1 is not ready. Install the missing packages from requirements.txt.")
        return 1

    try:
        from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv  # noqa: F401
        from stage1_routing.ts_gnn_router import TSGNNRouterAgent  # noqa: F401
    except Exception as exc:
        print(f"[FAIL] stage-1 imports: {exc}")
        return 1

    print("[ OK ] stage-1 module imports")
    print("Stage-1 environment is ready for tests and a short smoke run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
