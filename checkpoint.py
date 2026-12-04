import os
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx
from transformer import Transformer

CKPT_DIR = os.path.abspath(os.environ.get("CKPT_DIR", "checkpoints"))   # e.g. CKPT_DIR=/kaggle/working/checkpoints

def save(model, optimizer, name="addition"):
    ckpt = ocp.StandardCheckpointer()
    _, m_state = nnx.split(model)
    _, o_state = nnx.split(optimizer)
    ckpt.save(os.path.join(CKPT_DIR, name, "model"), m_state, force=True)
    ckpt.save(os.path.join(CKPT_DIR, name, "optimizer"), o_state, force=True)
    ckpt.wait_until_finished()

def load_resized(config, name, vocab_size=14, copy_row=10):
    """Load a checkpoint and grow its vocab: new embedding rows copy row `copy_row` ("+"), new head columns are 0."""
    model = load_model(config, name)
    new_cfg = {**config, "vocab_size": vocab_size}
    graphdef, _ = nnx.split(nnx.eval_shape(lambda: Transformer(new_cfg, nnx.Rngs(0))))
    _, state = nnx.split(model)
    emb, head = state["embeddings"]["gen_emb"]["embedding"], state["head"]["kernel"]
    extra = vocab_size - config["vocab_size"]
    emb.set_value(jnp.concatenate([emb[...], jnp.repeat(emb[...][copy_row:copy_row + 1], extra, axis=0)]))
    head.set_value(jnp.concatenate([head[...], jnp.zeros((head.shape[0], extra), head.dtype)], axis=1))
    return nnx.merge(graphdef, state)

def load_model(config, name="addition"):
    abstract = nnx.eval_shape(lambda: Transformer(config, nnx.Rngs(0)))
    graphdef, abstract_state = nnx.split(abstract)
    state = ocp.StandardCheckpointer().restore(
        os.path.join(CKPT_DIR, name, "model"), abstract_state)
    return nnx.merge(graphdef, state)