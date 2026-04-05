# Test model catalog

CAD files used by integration tests (load STEP/IGES → Assembly). Paths are relative to this directory.

## STEP (`step_files/`)

| File | Description |
|------|-------------|
| `Xcelite L4G Pliers.step` | Single-assembly or single-part STEP (same part as IGES for cross-format comparison). |
| `Netzsch NM053BY 230,400V_ 1,25Kw.stp` | STEP with comma in filename; from STEP Tools. |

## IGES (`iges_files/`)

| File | Description |
|------|-------------|
| `Xcelite L4G Pliers.iges` | Single-part IGES; same part as STEP for cross-format comparison. |

## Usage in tests

Use the `test_resources_dir` fixture (from `tests/conftest.py`) to get the path to this directory, then e.g. `test_resources_dir / "step_files" / "Xcelite L4G Pliers.step"`.
