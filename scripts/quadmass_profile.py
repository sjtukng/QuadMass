"""Compare fused attention backends for QuadMass mass bias and GQA."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv

from quadmass import biased_mask
from quadmass_chartqa import write_json


def profile():
    device = "cuda"
    torch.manual_seed(4)
    result = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    flex = torch.compile(flex_attention, dynamic=False)
    for phase in ("prefill", "decode"):
        rows = []
        for n in (224, 450):
            q_len = n if phase == "prefill" else 1
            q = torch.randn(1, 28, q_len, 128, device=device, dtype=torch.bfloat16)
            k = torch.randn(1, 4, n, 128, device=device, dtype=q.dtype)
            v = torch.randn_like(k)
            bias = torch.randint(1, 24, (n,), device=device).float().log()
            mask = biased_mask(bias, torch.float32, phase == "prefill")

            def score_mod(score, _batch, _head, qi, ki):
                score = score + bias[ki]
                return torch.where(qi >= ki, score, -float("inf")) if phase == "prefill" else score

            options = {
                "sdpa_fp32_additive": lambda: F.scaled_dot_product_attention(
                    q, repeat_kv(k, 7), repeat_kv(v, 7), attn_mask=mask),
                "sdpa_bf16_additive": lambda: F.scaled_dot_product_attention(
                    q, repeat_kv(k, 7), repeat_kv(v, 7), attn_mask=mask.to(q.dtype)),
                "flex_fp32_score_mod": lambda: flex(q, k, v, score_mod=score_mod, enable_gqa=True),
            }
            if phase == "decode":
                # Transformers' SDPA path treats the 7 query heads per KV head
                # as a query-length axis for the one-token, noncausal mask.
                options["sdpa_packed_gqa_fp32"] = lambda: F.scaled_dot_product_attention(
                    q.reshape(1, 4, 7, 128), k, v, attn_mask=mask).reshape(1, 28, 1, 128)
            expected = F.scaled_dot_product_attention(q.float(), repeat_kv(k, 7).float(),
                                                       repeat_kv(v, 7).float(), attn_mask=mask)
            modes = {}
            for name, call in options.items():
                try:
                    actual = call()
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                        call()
                    kernels = [e.key for e in prof.key_averages() if (
                        "scaled_dot_product" in e.key or "triton" in e.key.lower() or "Compiled" in e.key)]
                    times = []
                    for _ in range(5):
                        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        a.record()
                        for _ in range(30):
                            call()
                        b.record()
                        b.synchronize()
                        times.append(a.elapsed_time(b) / 30)
                    modes[name] = {"p50_ms": statistics.median(times), "operator": kernels,
                                   "max_abs_error_vs_fp32": float((actual.float() - expected).abs().max())}
                except (RuntimeError, AssertionError, ImportError) as error:
                    modes[name] = {"unavailable": str(error)[:1500]}
            rows.append({"query_tokens": q_len, "key_tokens": n, "modes": modes})
        result[phase] = rows
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    output = Path(sys.argv[1])
    write_json(output, profile())
