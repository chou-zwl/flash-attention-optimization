"""Explicit configurations; no performance-derived tuning yet."""
MODES = ('baseline', 'prefill_only', 'decode_only', 'full_custom')
BACKENDS = {m: 'fa_' + m for m in MODES if m != 'baseline'}

def expected_calls(mode, layers, steps):
    p, d = layers, layers * (steps - 1)
    return {'v32': p if mode in ('prefill_only', 'full_custom') else 0,
            'v11': d if mode in ('decode_only', 'full_custom') else 0,
            'sdpa': (p if mode == 'decode_only' else 0) + (d if mode == 'prefill_only' else 0)}
