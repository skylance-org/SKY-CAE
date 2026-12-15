"""Material library loader."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

LIBRARY_PATH = Path(__file__).with_name("library.yaml")


@dataclass
class Material:
    name: str
    category: str
    E: float
    nu: float
    rho: float
    failure: str = "ductile"            # ductile | brittle
    yield_: float | None = None
    ultimate: float | None = None
    strength_in_layer: float | None = None
    strength_cross_layer: float | None = None
    anisotropy: str = "isotropic"       # isotropic | layered | fibre
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Material":
        d = dict(d)
        if "yield" in d:
            d["yield_"] = d.pop("yield")
        # YAML 1.1 reads "210e9" as a string; make every numeric field a float
        for k in ("E", "nu", "rho", "yield_", "ultimate", "strength_in_layer", "strength_cross_layer"):
            if d.get(k) is not None:
                d[k] = float(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["yield"] = d.pop("yield_")
        return {k: v for k, v in d.items() if v is not None and v != ""}

    # strengths used by the post-processor
    @property
    def strength_primary(self) -> float:
        """Strength compared to von Mises (ductile) or max principal (brittle)."""
        if self.failure == "ductile" and self.yield_:
            return self.yield_
        return self.ultimate or self.strength_in_layer or self.yield_ or 0.0

    @property
    def is_layered(self) -> bool:
        return self.anisotropy in ("layered", "fibre") and bool(self.strength_cross_layer)

    @property
    def G(self) -> float:
        return self.E / (2 * (1 + self.nu))


class MaterialLibrary:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else LIBRARY_PATH
        self.materials: dict[str, Material] = {}
        self.load()

    def load(self) -> None:
        with open(self.path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        self.materials = {m["name"]: Material.from_dict(m) for m in data["materials"]}

    def save(self, path: Path | None = None) -> None:
        path = Path(path) if path else self.path
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump({"materials": [m.to_dict() for m in self.materials.values()]},
                           fh, sort_keys=False, allow_unicode=True)

    def __getitem__(self, name: str) -> Material:
        return self.materials[name]

    def __contains__(self, name: str) -> bool:
        return name in self.materials

    def names(self, category: str | None = None) -> list[str]:
        return [n for n, m in self.materials.items() if category is None or m.category == category]

    def categories(self) -> list[str]:
        seen = []
        for m in self.materials.values():
            if m.category not in seen:
                seen.append(m.category)
        return seen

    def add(self, mat: Material) -> None:
        self.materials[mat.name] = mat

    def guess(self, text: str) -> Material | None:
        """Best-effort match of a CAD material / part name against the library."""
        t = (text or "").lower()
        if not t:
            return None
        scores = []
        for name, m in self.materials.items():
            words = [w for w in name.lower().replace("(", " ").replace(")", " ").replace(",", " ").split() if len(w) > 2]
            score = sum(1 for w in words if w in t)
            if score:
                scores.append((score, name))
        if not scores:
            return None
        scores.sort(reverse=True)
        return self.materials[scores[0][1]]
