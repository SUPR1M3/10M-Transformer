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