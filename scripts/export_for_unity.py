#!/usr/bin/env python3
"""Export a STEP/IGES file to .cadmesh for Unity.

Usage:
    python scripts/export_for_unity.py model.step output.cadmesh
    python scripts/export_for_unity.py model.iges output.cadmesh
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robotics_olp.app.services.model_loader import load_model
from robotics_olp.config.models import CadConfig
from robotics_olp.export.unity_format import export_assembly


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CAD model to Unity .cadmesh format")
    parser.add_argument("input", help="Path to STEP or IGES file")
    parser.add_argument("output", help="Output .cadmesh path")
    parser.add_argument("--deflection", type=float, default=0.1, help="Tessellation deflection (mm)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} does not exist", file=sys.stderr)
        sys.exit(1)

    config = CadConfig()
    config.linear_deflection_step = args.deflection
    config.linear_deflection_iges = args.deflection

    print(f"Loading {input_path.name}...")
    t0 = time.perf_counter()
    assembly = load_model(str(input_path), config)
    t1 = time.perf_counter()
    print(f"  Loaded in {t1 - t0:.2f}s")

    print(f"Exporting to {args.output}...")
    t0 = time.perf_counter()
    out = export_assembly(assembly, args.output)
    t1 = time.perf_counter()
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"  Exported {size_mb:.2f} MB in {t1 - t0:.2f}s")
    print(f"  → {out}")


if __name__ == "__main__":
    main()
