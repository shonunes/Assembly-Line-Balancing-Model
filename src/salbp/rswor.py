# SPDX-FileCopyrightText: 2026 Carlos M. Fonseca <cmfonsec@dei.uc.pt>
#
# SPDX-License-Identifier: Apache-2.0

import math, random

def sparse_fisher_yates_iter(n):
    """Sparse Fisher-Yates Sampler.
       See <https://doi.org/10.48550/arXiv.2104.05091>."""
    p = dict()
    for i in range(n-1, -1, -1):
        r = random.randrange(i+1)
        yield p.get(r, r)
        if i != r:
            # p[r] = p.pop(i, i) # saves memory, takes time
            p[r] = p.get(i, i) # lazy, but faster

def lcg_iter(n):
    "Pseudorandom sampling without replacement in O(1) space"
    if n > 0:
        a = 5 # always 5
        m = 1 << math.ceil(math.log2(n))
        if m > 1:
            c = random.randrange(1, m, 2)   # random odd number
            x = random.randrange(m)         # random starting value
            for _ in range(m):
                if x < n: yield x
                x = (a * x + c) % m
        else:
            yield 0

