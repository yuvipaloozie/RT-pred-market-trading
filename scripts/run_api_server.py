"""Launch the RT-Quant Phase 4 JSON API server (default: http://127.0.0.1:8010)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Never shadow the active environment with incompatible native extensions.
if any((ROOT / ".pylibs/numpy/_core").glob(f"*.cp{sys.version_info.major}{sys.version_info.minor}-*.pyd")):
    sys.path.append(str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

from rt_quant.app.api_server import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Start RT-Quant Phase 4 JSON API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
