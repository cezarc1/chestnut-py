"""A host model of the elementwise random kernel (``amd_vector``'s operations 15 and 16).

The kernel's element ``i`` hashes ``seed + offset + i`` (``2i`` and ``2i + 1`` for a normal value)
with ``chestnut_splitmix64`` (``kernels/chestnut_common.hip.h``), the sum wrapping at 64 bits.
A uniform value is the hash's top 24 bits times 2**-24: a float32 exactly, so this model gives
the kernel's values bit for bit on any card. A normal value is Box-Muller on two such values in
float32 with the device library's ``logf``, ``sqrtf`` and ``cosf``; here the same formula runs
in float64, so the model is close to the kernel's values (about 1e-6 relative), not equal.
"""

import math

_MASK = 0xFFFFFFFFFFFFFFFF
_TWO_PI_F32 = 6.2831854820251465  # the kernel's 6.283185307179586f, rounded to float32


def splitmix64(x: int) -> int:
    x &= _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def _unit(seed: int, offset: int, counter: int) -> float:
    return (splitmix64(seed + offset + counter) >> 40) * 2.0**-24


def uniform(seed: int, offset: int, count: int) -> list[float]:
    """Return RANDOM_UNIFORM's ``count`` values for ``AmdRandomSpec(seed, offset)``, exactly."""
    return [_unit(seed, offset, i) for i in range(count)]


def normal(seed: int, offset: int, count: int) -> list[float]:
    """Return RANDOM_NORMAL's ``count`` values, to about 1e-6 relative (see the top)."""
    values = []
    for i in range(count):
        u1 = 1.0 - _unit(seed, offset, 2 * i)  # in (0, 1]: log never sees 0
        u2 = _unit(seed, offset, 2 * i + 1)
        values.append(math.sqrt(-2.0 * math.log(u1)) * math.cos(_TWO_PI_F32 * u2))
    return values
