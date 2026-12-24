"""RNS modulus chains for the libraries that take their primes from the application (SEAL, Lattigo).

The data primes are chosen from the top level down, each the free prime (= 1 mod 2N) nearest to the scale of its
level, and the scale of the level below is Delta_{l-1} = Delta_l^2 / q_l. Every ciphertext at level l then has
exactly the scale Delta_l, as in OpenFHE's FLEXIBLEAUTO, and the scales stay within about 1e-6 of 2^scale. The first
prime q0 and the special primes of key switching are the largest free primes below their bit sizes.

``HE_STANDARD`` is the table of the Homomorphic Encryption Standard for uniform ternary secrets and classical
attacks, extended to 2^16 and 2^17 as OpenFHE does: the largest log2(Q * P) for 128, 192 and 256 bits of security.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

#: ring dimension -> {security level: largest log2(QP)}
HE_STANDARD = {
    1024: {"128_classic": 27, "192_classic": 19, "256_classic": 14},
    2048: {"128_classic": 54, "192_classic": 37, "256_classic": 29},
    4096: {"128_classic": 109, "192_classic": 75, "256_classic": 58},
    8192: {"128_classic": 218, "192_classic": 152, "256_classic": 118},
    16384: {"128_classic": 438, "192_classic": 305, "256_classic": 237},
    32768: {"128_classic": 881, "192_classic": 611, "256_classic": 476},
    65536: {"128_classic": 1747, "192_classic": 1199, "256_classic": 929},
    131072: {"128_classic": 3523, "192_classic": 2411, "256_classic": 1866},
}

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def max_modulus_bits(ring_dim: int, security_level: str) -> int | None:
    """Largest secure log2(QP) for the ring, None when the level is "none" (no limit) or the ring is not tabulated."""
    if security_level == "none":
        return None
    return HE_STANDARD.get(int(ring_dim), {}).get(security_level)


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24 (all 64-bit integers)."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def largest_prime_below(bound: int, step: int, used: set[int]) -> int:
    """Largest prime q = 1 mod step with q < bound, not in ``used``."""
    q = (bound - 1) // step * step + 1
    while q >= bound:
        q -= step
    while q > step:
        if q not in used and is_prime(q):
            return q
        q -= step
    raise ValueError(f"no prime = 1 mod {step} below {bound}")


def nearest_prime(target: float, step: int, used: set[int]) -> int:
    """The prime q = 1 mod step nearest to ``target``, not in ``used``."""
    base = int(round((target - 1) / step)) * step + 1
    for k in range(0, 1 << 20):
        for q in ((base + k * step, base - k * step) if k else (base,)):
            if q > step and q not in used and is_prime(q):
                return q
    raise ValueError(f"no prime = 1 mod {step} near {target:.4g}")


@lru_cache(maxsize=256)
def modulus_chain(ring_dim: int, depth: int, scale_bits: int, first_mod_bits: int,
                  special_bits: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """(q, p, scales): q = (q0, ..., q_depth), p = the special primes, scales[l] = Delta_l of level l (0..depth)."""
    step = 2 * ring_dim
    used: set[int] = set()
    special = []
    for bits in special_bits:
        special.append(largest_prime_below(1 << bits, step, used))
        used.add(special[-1])
    q0 = largest_prime_below(1 << first_mod_bits, step, used)
    used.add(q0)
    scales = [0.0] * (depth + 1)
    data = [0] * (depth + 1)
    scales[depth] = float(2 ** scale_bits)
    for level in range(depth, 0, -1):
        q = nearest_prime(scales[level], step, used)
        used.add(q)
        data[level] = q
        scales[level - 1] = scales[level] * scales[level] / q
    data[0] = q0
    return tuple(data), tuple(special), tuple(scales)


def modulus_bits(primes: Sequence[int]) -> int:
    """log2 of the product of the primes, rounded up."""
    product = 1
    for q in primes:
        product *= q
    return product.bit_length()
