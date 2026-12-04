import tempfile
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
import checkpoint
from config import make_config
from data_gen import sample_batch
from transformer import Transformer, Optimizer


def test_resize(arch):
    cfg = make_config(2, 32, max_digits=10, arch=arch)
    model = Transformer(cfg, nnx.Rngs(0))
    checkpoint.CKPT_DIR = tempfile.mkdtemp()
    checkpoint.save(model, Optimizer(model, cfg, stepct=10), name="tiny")

    old = checkpoint.load_model(cfg, "tiny")
    new = checkpoint.load_resized(cfg, "tiny", vocab_size=14)
    x = sample_batch(jax.random.key(0), 256, 10)[:, :-1]
    lo, ln = old(x)[0], new(x)[0]
    assert ln.shape[-1] == 14 and lo.shape[-1] == 13
    assert jnp.allclose(lo, ln[..., :13], atol=1e-6), float(jnp.abs(lo - ln[..., :13]).max())
    assert (ln[..., 13] == 0).all()
    emb = new.embeddings.gen_emb.embedding[...]
    assert (emb[13] == emb[10]).all() and (emb[:13] == old.embeddings.gen_emb.embedding[...]).all()
    print(f"{arch}: resized logits match (max diff {float(jnp.abs(lo - ln[..., :13]).max()):.1e})")


if __name__ == "__main__":
    for arch in ["dense", "moe"]:
        test_resize(arch)
