"""
The unit of the measured signals.

A measurement file holds numbers only, and what they are differs from
machine to machine: the power on each foil [W], that power over the
channel's etendue (a radiance [W/(m2 sr)]), or the line-integrated
emissivity (a brightness [W/m2], 4 pi times the radiance). The run config
says which (`data_units`, for the run or for one camera), and the data are
converted to the unit of the models when they are loaded:

    brightness = 4 pi * radiance = 4 pi * power / etendue

A unit is written as a quantity ("Power", "Radiance", "Brightness", in SI)
or as the unit itself, with an SI prefix and cm2 or mm2 where the files
have them: "W/m2", "kW/m2", "W/cm2", "W/(m2 sr)", "W m-2 sr-1", "mW", ...
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

QUANTITIES = ("Power", "Radiance", "Brightness")
SI_UNIT = {"Power": "W", "Radiance": "W/(m2 sr)", "Brightness": "W/m2"}
EXAMPLES = "Power, Radiance, Brightness, or a unit such as W, W/m2, kW/m2, W/cm2, W/(m2 sr)"

_PREFIX = {"": 1.0, "G": 1.0e9, "M": 1.0e6, "k": 1.0e3, "m": 1.0e-3, "u": 1.0e-6, "µ": 1.0e-6, "μ": 1.0e-6}
_WATT = re.compile(r"^(G|M|k|m|u|µ|μ)?W$")  # case matters: mW and MW
_AREA = {"m": 1.0, "cm": 1.0e-4, "mm": 1.0e-6}  # m2 in one of them
_TERM = re.compile(r"^([A-Za-z]+)(-?\d+)?$")


@dataclass(frozen=True)
class DataUnit:
    quantity: str  # Power, Radiance or Brightness
    to_si: float  # multiplies a value in this unit to give W, W/(m2 sr) or W/m2
    text: str  # as it was written

    @property
    def label(self) -> str:
        """As written, with the quantity when the text does not already say it: 'W/(m2 sr) (Radiance)'."""
        return self.text if self.text.lower() == self.quantity.lower() else f"{self.text} ({self.quantity})"

    def same_as(self, other: "DataUnit") -> bool:
        return self.quantity == other.quantity and bool(np.isclose(self.to_si, other.to_si, rtol=1e-9))


def parse(text) -> DataUnit:
    """The unit a run config (or a data file's label) names; ValueError with the accepted forms otherwise."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    if isinstance(text, DataUnit):
        return text
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"a data unit is one of {EXAMPLES}; got {text!r}")
    written = text.strip()
    for quantity in QUANTITIES:
        if written.lower() == quantity.lower():
            return DataUnit(quantity, 1.0, quantity)

    cleaned = written.replace("²", "2").replace("¹", "1").replace("⁻", "-").replace("^", "").replace("**", "").replace("·", " ").replace("*", " ")
    over, _, under = cleaned.partition("/")
    spaced = str.maketrans({"(": " ", ")": " ", "/": " ", "[": " ", "]": " "})
    terms = [(t, +1) for t in over.translate(spaced).split()] + [(t, -1) for t in under.translate(spaced).split()]

    scale, watts, area, solid = 1.0, 0, 0, 0
    for term, side in terms:
        if side > 0 and _WATT.match(term):
            scale *= _PREFIX[term[:-1]]
            watts += 1
            continue
        m = _TERM.match(term)
        if not m:
            raise ValueError(f"cannot read the data unit {written!r} (at {term!r}); it is one of {EXAMPLES}")
        name, power = m.group(1), side * int(m.group(2) or 1)
        if name in _AREA and power == -2:
            scale /= _AREA[name]
            area += 1
        elif name == "sr" and power == -1:
            solid += 1
        else:
            raise ValueError(f"cannot read the data unit {written!r} (at {term!r}); it is one of {EXAMPLES}")
    kind = {(1, 0, 0): "Power", (1, 1, 1): "Radiance", (1, 1, 0): "Brightness"}.get((watts, area, solid))
    if kind is None:
        raise ValueError(f"the data unit {written!r} is not a power [W], a radiance [W/(m2 sr)] or a brightness [W/m2]; it is one of {EXAMPLES}")
    return DataUnit(kind, scale, written)


def needs_etendue(unit: DataUnit, target: str) -> bool:
    """Whether converting between them takes each channel's etendue (one of them is a power, the other is not)."""
    return (unit.quantity == "Power") != (target == "Power")


def factor(unit: DataUnit, target: str, etendue=None):
    """
    What multiplies a value in `unit` to give the quantity `target` in SI
    (W, W/(m2 sr) or W/m2). etendue [m2 sr]: of the channel(s), needed
    when one of the two is a power; the result then has its shape.
    """
    if target not in QUANTITIES:
        raise ValueError(f"units must be one of {QUANTITIES}, got {target!r}")
    if needs_etendue(unit, target):
        if etendue is None:
            raise ValueError(f"converting {unit.label} to {target} needs each channel's etendue")
        etendue = np.asarray(etendue, dtype=float)
    four_pi = 4.0 * np.pi
    to_brightness = {"Brightness": 1.0, "Radiance": four_pi, "Power": None if etendue is None else four_pi / etendue}[unit.quantity]
    from_brightness = {"Brightness": 1.0, "Radiance": 1.0 / four_pi, "Power": None if etendue is None else etendue / four_pi}[target]
    if unit.quantity == target:
        return unit.to_si
    return unit.to_si * to_brightness * from_brightness
