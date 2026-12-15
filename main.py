"""Fast factorer for batches of integers up to 2^62 - 1.

Strategy, cheapest test first:
  1. Chunked primorial gcd: one C-speed gcd per chunk of 256 primes
     (primes up to 10007) strips every small factor, replacing over a
     thousand Python-level trial divisions. Sub-chunks of 32 primes
     pinpoint which primes in a hit chunk actually divide the number.
  2. Deterministic Miller-Rabin, with the base set shrunk to what the
     magnitude of the remainder actually needs (three bases below
     4.8e9, five below 2.2e12, the seven known bases above that).
  3. Perfect-square / perfect-cube checks via isqrt and a few Fermat
     steps, so prime powers and close prime pairs never reach rho.
  4. Pollard-Brent with batched gcd and an unrolled inner loop.
"""

import os
import sys
from math import gcd, isqrt


def _chunks(limit=10007, width=256, sub_width=32):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * ((limit - i * i) // i + 1)
    primes = [i for i in range(2, limit + 1) if sieve[i]]
    out = []
    for j in range(0, len(primes), width):
        group = primes[j : j + width]
        subs = []
        prod = 1
        for k in range(0, len(group), sub_width):
            sub = group[k : k + sub_width]
            sub_prod = 1
            for p in sub:
                sub_prod *= p
            prod *= sub_prod
            subs.append((sub_prod, sub))
        out.append((prod, group[0], subs))
    return out


CHUNKS = _chunks()
SMALL_LIMIT_SQ = 10007 * 10007

# Deterministic Miller-Rabin base sets by magnitude (Jaeschke /
# Sorenson-Webster bounds; the last set decides everything < 2^64).
_TIERS = (
    (4759123141, (2, 7, 61)),
    (2152302898747, (2, 3, 5, 7, 11)),
    (1 << 64, (2, 325, 9375, 28178, 450775, 9780504, 1795265022)),
)


def is_prime(n):
    """n is coprime to every prime <= 10007 and n > 10007**2."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for bound, bases in _TIERS:
        if n < bound:
            break
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def brent(n):
    """Return a nontrivial factor of composite n."""
    c = 1
    while True:
        y = 2
        r = 1
        g = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r // 4):
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
            for _ in range(r % 4):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                m = r - k
                if m > 256:
                    m = 256
                for _ in range(m // 4):
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                for _ in range(m % 4):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 256
            r <<= 1
            if r > 1 << 23:  # pathological polynomial; restart
                g = n
                break
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def factor_rest(n, out):
    """Factor n (coprime to all primes <= 10007) into out."""
    stack = [n]
    while stack:
        n = stack.pop()
        if n == 1:
            continue
        if n <= SMALL_LIMIT_SQ or is_prime(n):
            out.append(n)
            continue
        r = isqrt(n)
        if r * r == n:
            stack.append(r)
            stack.append(r)
            continue
        r = round(n ** (1 / 3))
        while (r + 1) ** 3 <= n:
            r += 1
        while r ** 3 > n:
            r -= 1
        if r ** 3 == n:
            stack.extend((r, r, r))
            continue
        # A few Fermat steps: catches prime pairs that sit close
        # together, which rho would need ~sqrt(p) steps to split.
        a = isqrt(n) + 1
        b2 = a * a - n
        for _ in range(32):
            b = isqrt(b2)
            if b * b == b2 and a - b > 1:
                stack.append(a - b)
                stack.append(a + b)
                break
            b2 += 2 * a + 1
            a += 1
        else:
            d = brent(n)
            stack.append(d)
            stack.append(n // d)


def factor(n):
    out = []
    for prod, first, subs in CHUNKS:
        if n == 1 or first * first > n:
            break
        g = gcd(n, prod)
        if g == 1:
            continue
        for sub_prod, sub in subs:
            if g == 1 or n == 1:
                break
            gg = gcd(g, sub_prod)
            if gg == 1:
                continue
            for p in sub:
                if gg % p == 0:
                    while n % p == 0:
                        n //= p
                        out.append(p)
                    gg //= p
                    g //= p
                    if gg == 1:
                        break
    if n > 1:
        factor_rest(n, out)
    out.sort()
    return out


def solve(data):
    nums = list(map(int, data.split()))
    cache = {}
    lines = []
    for x in nums[1 : 1 + nums[0]]:
        line = cache.get(x)
        if line is None:
            line = " ".join(map(str, factor(x)))
            cache[x] = line
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        stem = name[:-3] if name.endswith(".in") else name
        with open("/output/" + stem + ".out", "w") as fh:
            fh.write(solve(data))
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
