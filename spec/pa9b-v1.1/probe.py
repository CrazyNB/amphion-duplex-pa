"""Local CPU correctness probe, random miniature Qwen3.5 text weights only.
No external data, AmphionLive weights, CUDA, benchmark latency or TTS required.
"""
from copy import copy, deepcopy
import json
import torch
import transformers
from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM

torch.set_num_threads(1)
torch.manual_seed(919)
config = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=16, linear_conv_kernel_dim=4, linear_key_head_dim=16,
    linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    rope_parameters={"rope_type":"default", "rope_theta":10000.0,
                     "partial_rotary_factor":1.0, "mrope_section":[3,3,2]},
    max_position_embeddings=256)
config._attn_implementation = "eager"
model = Qwen3_5ForCausalLM(config).eval()
model.requires_grad_(False)
prefix = [2, 14, 61, 72, 19, 48, 81, 17, 54, 9, 3, 31]
continuation = [23, 8, 15, 16, 4, 54]
args = [33, 24, 6, 92, 93, 7]
ids = lambda seq: torch.tensor([seq], dtype=torch.long)
def err(x,y): return float((x-y).abs().max().detach())

def new_cache():
    return model(ids(prefix), use_cache=True).past_key_values

def advance(cache, seq):
    logits = []
    for token in seq:
        y = model(ids([token]), past_key_values=cache, use_cache=True)
        cache = y.past_key_values
        logits.append(y.logits[:, -1])
    return torch.stack(logits, dim=1)

def split_layers(cache, isolate_linear):
    """Valid only for this version and layout of HF DynamicCache, never StaticCache."""
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer, DynamicCache
    if type(cache) is not DynamicCache:
        raise ValueError("unrecognized cache")
    out = copy(cache)
    out.layers = []
    for layer in cache.layers:
        if type(layer) is DynamicLayer:
            # This specific dynamic layer appends by assigning a new torch.cat result.
            # Both layer objects may read the old tensor, neither may mutate it.
            out.layers.append(copy(layer))
        elif type(layer) is LinearAttentionLayer:
            out.layers.append(deepcopy(layer) if isolate_linear else copy(layer))
        else:
            raise ValueError(type(layer))
    return out

@torch.no_grad()
def test_cache():
    clean = advance(new_cache(), continuation)
    worker_ref = advance(new_cache(), args)
    out = {"torch": torch.__version__, "transformers": transformers.__version__,
           "seed": 919, "weights":"random_4_layers_width_64_qwen3_5_text_CPU_FP32"}
    for label, fork in [('shallow',copy), ('layers_only',lambda c:split_layers(c,False)),
                        ('private_linear',lambda c:split_layers(c,True)), ('independent',deepcopy)]:
        base = new_cache()
        worker = fork(base)
        prev = int(base.get_seq_length())
        first = base.layers[0]
        c0 = first.conv_states[0].clone()
        r0 = first.recurrent_states[0].clone()
        w = advance(worker, args)
        entry = {"parent_slots_before":prev, "parent_slots_after_worker":int(base.get_seq_length()),
                 "conv_parent_changed":not torch.equal(c0, first.conv_states[0]),
                 "rec_parent_changed":not torch.equal(r0, first.recurrent_states[0]),
                 "worker_max_abs_error":err(w,worker_ref),
                 "main_max_abs_error":err(advance(base, continuation), clean)}
        out[label] = entry
    rows = torch.tensor([prefix+continuation,prefix+args])
    ref = model(rows, use_cache=False).logits[:,len(prefix):]
    out['parallel_main_vs_stream'] = err(ref[:1],clean)
    out['parallel_worker_vs_stream'] = err(ref[1:],worker_ref)
    if not (out['shallow']['main_max_abs_error'] > 1e-4 and
            out['layers_only']['main_max_abs_error'] > 1e-4 and
            out['private_linear']['main_max_abs_error'] < 1e-5 and
            out['private_linear']['worker_max_abs_error'] < 1e-5 and
            out['independent']['main_max_abs_error'] < 1e-5 and
            out['independent']['worker_max_abs_error'] < 1e-5 and
            max(out['parallel_main_vs_stream'],out['parallel_worker_vs_stream']) < 1e-5):
        raise RuntimeError(out)
    return out

class RankUpdate(torch.nn.Module):
    def __init__(self, orig):
        super().__init__()
        self.orig = orig
        self.a = torch.nn.Linear(orig.in_features, 4, bias=False)
        self.b = torch.nn.Linear(4, orig.out_features, bias=False)
        torch.nn.init.zeros_(self.b.weight)
    def forward(self, x): return self.orig(x) + self.b(self.a(x))

def test_branch_grad():
    layer = model.model.layers[-1].self_attn
    layer.q_proj = RankUpdate(layer.q_proj)
    rows = torch.tensor([prefix+continuation, prefix+args])
    inputs = model.get_input_embeddings()(rows).detach().requires_grad_(True)
    y = model(inputs_embeds=inputs, use_cache=False).logits
    # Force first two worker tokens as control. Only predict the remaining four.
    target = rows.clone()
    target[0] = -100
    target[1,:len(prefix)+2] = -100
    loss = torch.nn.functional.cross_entropy(y[:,:-1].reshape(-1,128),target[:,1:].reshape(-1))
    loss.backward()
    stats = {"worker_prefix_grad":float(inputs.grad[1,:len(prefix)].norm()),
             "main_input_grad":float(inputs.grad[0].norm()),
             "shared_rank_update_grad":float(layer.q_proj.b.weight.grad.norm())}
    if not(stats['worker_prefix_grad'] > 0 and stats['main_input_grad'] == 0
           and stats['shared_rank_update_grad'] > 0):
        raise RuntimeError(stats)
    return stats

if __name__ == "__main__":
    results = test_cache()
    results.update(test_branch_grad())
    print(json.dumps(results, indent=2))
