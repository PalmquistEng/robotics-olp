"""
Material library: registry of known materials with JSON persistence.

Ships with a bundled ``data/materials.json`` that is loaded on first
construction.  User materials can be loaded from / saved to any JSON file.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from robotics_olp.domain.model.material import Material, MaterialJsonEntry

_log = logging.getLogger(__name__)

_BUNDLED_JSON = Path(__file__).resolve().parents[2] / "data" / "materials.json"


class MaterialLibrary:
    """In-memory registry of materials, keyed by name.

    Loads the bundled ``materials.json`` on construction.
    """

    def __init__(self, json_path: Path | None = None) -> None:
        self._materials: dict[str, Material] = {}
        source = json_path or _BUNDLED_JSON
        if source.exists():
            self.load_json(source)
        else:
            _log.warning("Bundled materials.json not found at %s", source)

    # -- Read access --------------------------------------------------------

    @property
    def names(self) -> list[str]:
        return sorted(self._materials.keys())

    @property
    def categories(self) -> list[str]:
        """Sorted unique category names."""
        return sorted({m.category for m in self._materials.values()})

    def by_category(self) -> dict[str, list[Material]]:
        """Materials grouped by category, both levels sorted alphabetically."""
        groups: dict[str, list[Material]] = {}
        for mat in self._materials.values():
            groups.setdefault(mat.category, []).append(mat)
        for mats in groups.values():
            mats.sort(key=lambda m: m.name)
        return dict(sorted(groups.items()))

    def search(self, query: str) -> list[Material]:
        """Case-insensitive substring search across name and category."""
        q = query.lower()
        return sorted(
            (m for m in self._materials.values() if q in m.name.lower() or q in m.category.lower()),
            key=lambda m: m.name,
        )

    def get(self, name: str) -> Material | None:
        return self._materials.get(name)

    def add(self, material: Material) -> None:
        self._materials[material.name] = material

    def remove(self, name: str) -> None:
        self._materials.pop(name, None)

    def __len__(self) -> int:
        return len(self._materials)

    def __iter__(self) -> Iterator[Material]:
        return iter(self._materials.values())

    # -- JSON persistence ---------------------------------------------------

    def load_json(self, path: str | Path) -> None:
        """Merge materials from a JSON file into the library."""
        path = Path(path)
        if not path.exists():
            _log.warning("Material file not found: %s", path)
            return
        with path.open() as f:
            data = json.load(f)
        for name, raw in data.items():
            try:
                entry = MaterialJsonEntry.model_validate(raw)
            except Exception as e:
                _log.warning("Skipping material %r: %s", name, e)
                continue
            self._materials[name] = Material(
                name=name,
                category=entry.category,
                density=entry.density,
                color=entry.color,
                metallic=entry.metallic,
                roughness=entry.roughness,
            )
        _log.info("Loaded %d materials from %s", len(data), path)

    def save_json(self, path: str | Path) -> None:
        """Save all materials to a JSON file."""
        data: dict[str, dict] = {}
        for mat in self._materials.values():
            entry = MaterialJsonEntry(
                category=mat.category,
                density=mat.density,
                color=mat.color,
                metallic=mat.metallic,
                roughness=mat.roughness,
            )
            raw = entry.model_dump()
            if raw["color"] is not None:
                raw["color"] = list(raw["color"])
            data[mat.name] = raw
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(data, f, indent=2)
        _log.info("Saved %d materials to %s", len(data), path)
