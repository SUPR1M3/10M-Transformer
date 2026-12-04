import jax
import jax.numpy as jnp
import numpy as np
from config import Config
from tokenizer import Tokenizer 
from functools import partial



def gen_data(config, tokenizer, test_split = 0.05):
    n= config["max_digits"]
    data = []
    lim = 10**n
    for a in range(lim):
        for b in range(lim):
            c = a+b
            a_st = str(a).rjust(n)
            b_st = str(b).rjust(n)
            c_st = str(c).rjust(n+1)
            data.append(a_st + "+" + b_st + "=" + c_st)
    encoded_data = np.array([tokenizer.encode(s) for s in data], dtype=np.int32)
    rng = np.random.default_rng(config["seed"])
    rng.shuffle(encoded_data)
    test_ct = int(len(data) * test_split)
    return encoded_data[test_ct:], encoded_data[:test_ct]


@partial(jax.jit, static_argnums=(1, 2))
def sample_batch(key, B, n):
    ka, kb = jax.random.split(key)
    da = jax.random.randint(ka, (B, n), 0, 10)       # digits, most significant first
    db = jax.random.randint(kb, (B, n), 0, 10)
    return format_batch(da, db)


@partial(jax.jit, static_argnums=(1, 2))
def sample_batch_k(key, B, n, k_a, k_b):
    """n-digit format, a with exactly k_a digits and b with exactly k_b (leading digit 1-9 if k > 1)."""
    ka, kb, kla, klb = jax.random.split(key, 4)
    pos = jnp.arange(n)

    def k_digits(kd, kl, k):
        d = jax.random.randint(kd, (B, n), 0, 10)
        lead = jax.random.randint(kl, (B, 1), 1, 10)
        d = jnp.where((pos == n - k) & (k > 1), lead, d)
        return jnp.where(pos >= n - k, d, 0)

    return format_batch(k_digits(ka, kla, k_a), k_digits(kb, klb, k_b))


def pad(d):                                                      # leading zeros → space
    seen = (jnp.cumsum(d, axis=1) > 0).at[:, -1].set(True)
    return jnp.where(seen, d, 12)


@partial(jax.jit, static_argnums=(1, 2))
def sample_batch_sub(key, B, n):
    """Like sample_batch but 'a-b=c' with a >= b (operands swapped per row where a < b)."""
    ka, kb = jax.random.split(key)
    da = jax.random.randint(ka, (B, n), 0, 10)
    db = jax.random.randint(kb, (B, n), 0, 10)
    diff = da - db
    first = jnp.argmax(diff != 0, axis=1)                       # first differing digit decides a < b
    swap = (jnp.take_along_axis(diff, first[:, None], axis=1) < 0)
    da, db = jnp.where(swap, db, da), jnp.where(swap, da, db)

    def sub_column(borrow, cols):                     # one column, right to left
        x, y = cols
        s = x - y - borrow
        return (s < 0).astype(jnp.int32), s % 10

    _, dc = jax.lax.scan(sub_column, jnp.zeros(B, jnp.int32), (da.T[::-1], db.T[::-1]))
    dc = jnp.concatenate([jnp.zeros((1, B), jnp.int32), dc[::-1]], axis=0).T   # (B, n+1), final borrow is 0

    minus, eq = jnp.full((B, 1), 13), jnp.full((B, 1), 11)
    return jnp.concatenate([pad(da), minus, pad(db), eq, pad(dc)], axis=1)


@partial(jax.jit, static_argnums=(1, 2))
def sample_batch_mixed(key, B, n):
    """Each row is addition or subtraction with probability 1/2."""
    ka, ks, kc = jax.random.split(key, 3)
    use_sub = jax.random.bernoulli(kc, 0.5, (B, 1))
    return jnp.where(use_sub, sample_batch_sub(ks, B, n), sample_batch(ka, B, n))


@partial(jax.jit, static_argnums=(1, 2))
def sample_batch_chain(key, B, n, L):
    """'a+b=c' in the n-digit format whose longest carry chain is exactly L columns (0 <= L <= n).

    A chain is a run of consecutive columns that each produce a carry (a+b+carry_in >= 10).
    For L >= 1 one chain starts at a random column s (a+b >= 10), the next L-1 columns have a+b = 9,
    and the column after it has a+b <= 8. Column s-1 must not carry into s. Other columns are random,
    but a column whose carry would make a run longer than L is redrawn with a+b+carry_in <= 9.
    """
    ks, ku = jax.random.split(key)
    s = jax.random.randint(ks, (B,), 0, n - L + 1)               # chain start, columns counted from the right
    u = jax.random.uniform(ku, (n, 4, B))                        # per column: free a, free b, forced a, forced b

    def pick(v, lo, hi):                                         # integer in [lo, hi] from a uniform v
        return lo + jnp.minimum((v * (hi - lo + 1)).astype(jnp.int32), hi - lo)

    def column(state, inp):                                      # one column, right to left
        carry, run = state
        j, (ua, ub, va, vb) = inp
        in_chain = (L > 0) & (j >= s) & (j < s + L)
        start, stop, before = in_chain & (j == s), (L > 0) & (j == s + L), (L > 0) & (j == s - 1)
        fa, fb = pick(ua, 0, 9), pick(ub, 0, 9)                  # free column
        too_long = (fa + fb + carry >= 10) & ((run + 1 > L) | before)
        m = 9 - carry                                            # no carry: a+b <= m
        na = pick(va, 0, m)
        nb = pick(vb, 0, m - na)
        a = jnp.where(too_long, na, fa)
        b = jnp.where(too_long, nb, fb)
        sa = pick(va, 1, 9)                                      # chain start: a+b >= 10
        a = jnp.where(start, sa, a)
        b = jnp.where(start, pick(vb, 10 - sa, 9), b)
        ma = pick(va, 0, 9)                                      # chain middle: a+b = 9
        a = jnp.where(in_chain & ~start, ma, a)
        b = jnp.where(in_chain & ~start, 9 - ma, b)
        ta = pick(va, 0, 8)                                      # after the chain: a+b <= 8
        a = jnp.where(stop, ta, a)
        b = jnp.where(stop, pick(vb, 0, 8 - ta), b)
        c = (a + b + carry >= 10).astype(jnp.int32)
        return (c, jnp.where(c == 1, run + 1, 0)), (a, b)

    zeros = jnp.zeros(B, jnp.int32)
    _, (da, db) = jax.lax.scan(column, (zeros, zeros), (jnp.arange(n), tuple(u.transpose(1, 0, 2))))
    return format_batch(da[::-1].T, db[::-1].T)                  # (B, n), most significant first


def longest_chain(a, b, n):
    """Plain Python reference: longest run of consecutive carry-producing columns."""
    carry = run = best = 0
    for _ in range(n):
        carry = int(a % 10 + b % 10 + carry >= 10)
        run = run + 1 if carry else 0
        best = max(best, run)
        a, b = a // 10, b // 10
    return best


def format_batch(da, db):
    """Digit arrays (B, n), most significant first -> token rows 'a+b=c' with leading zeros as spaces."""
    B = da.shape[0]

    def add_column(carry, cols):                      # one column, right to left
        x, y = cols
        s = x + y + carry
        return s // 10, s % 10

    carry, dc = jax.lax.scan(add_column, jnp.zeros(B, jnp.int32),(da.T[::-1], db.T[::-1]))
    dc = jnp.concatenate([carry[None], dc[::-1]], axis=0).T      # (B, n+1), most significant first

    plus, eq = jnp.full((B, 1), 10), jnp.full((B, 1), 11)
    return jnp.concatenate([pad(da), plus, pad(db), eq, pad(dc)], axis=1)


if __name__ == "__main__":
    config = Config().config
    tokenizer = Tokenizer()
    n = 10
    batch = sample_batch(jax.random.key(0), 1000, n)

    for r in batch:
        s = tokenizer.decode(r)
        assert len(s) == 3 * n + 3, s
        assert s[n] == "+" and s[2 * n + 1] == "=", s
        a, b, c = int(s[:n]), int(s[n + 1:2 * n + 1]), int(s[2 * n + 2:])
        assert a + b == c, s

    print("sampler OK")
    for r in batch[:3]:
        print(repr(tokenizer.decode(r)))

    batch = sample_batch_sub(jax.random.key(0), 1000, n)
    for r in batch:
        s = tokenizer.decode(r)
        assert len(s) == 3 * n + 3, s
        assert s[n] == "-" and s[2 * n + 1] == "=", s
        a, b, c = int(s[:n]), int(s[n + 1:2 * n + 1]), int(s[2 * n + 2:])
        assert a >= b and a - b == c, s

    print("subtraction sampler OK")
    for r in batch[:3]:
        print(repr(tokenizer.decode(r)))

    for L in range(n + 1):
        for r in sample_batch_chain(jax.random.key(L), 1000, n, L):
            s = tokenizer.decode(r)
            assert len(s) == 3 * n + 3 and s[n] == "+" and s[2 * n + 1] == "=", s
            a, b, c = int(s[:n]), int(s[n + 1:2 * n + 1]), int(s[2 * n + 2:])
            assert a + b == c and longest_chain(a, b, n) == L, (L, s)
    print("carry-chain sampler OK (L = 0..10)")
    for L in (0, 3, 10):
        print(L, repr(tokenizer.decode(sample_batch_chain(jax.random.key(0), 1, n, L)[0])))