"""
ApexGrid — Master CLI Entrypoint
================================
Thin shim delegating to the unified Typer CLI application.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apexgrid.cli.typer_app import app


def main() -> None:
    """Invoke the unified ApexGrid Typer CLI."""
    app()


if __name__ == "__main__":
    main()
