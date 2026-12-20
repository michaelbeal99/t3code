# Contextual vocabulary gate, offline development trial

Reject both prompts. The test isolates whether to canonicalize a known ambiguous span. It supplies the location and clean surrounding text, so these are optimistic inputs, not end-to-end speech results. Ten ordinary and ten technical uses of five terms were fixed before inference (intent.tsv SHA-256 9808df526d3dfb5455c5cde22de158e3fb3a6ecfc06e1d2c5295caf05d22efdb). No reference labels enter the prompt. Every response was Y or N.

| Policy                | False edits / 10 | Missed terms / 10 | Median ms |
| --------------------- | ---------------: | ----------------: | --------: |
| Always canonicalize   |               10 |                 0 |         — |
| Never canonicalize    |                0 |                10 |         — |
| Qwen2.5 0.5B direct   |               10 |                 2 |       165 |
| Qwen2.5 1.5B direct   |                7 |                 1 |       416 |
| Qwen2.5 0.5B examples |                0 |                10 |       203 |
| Qwen2.5 1.5B examples |                0 |                10 |       459 |

The larger direct model fixed one TypeScript ambiguity but still made seven unwanted edits. The examples shifted both models to constant refusal. Do not put either policy on the live path. Try a trained discriminative classifier with unseen terms, ordinary negatives, and an abstain option.

Run python3 intent_probe.py MODEL.gguf with llama-server on PATH. Direct runs used INTENT_THREADS=2 and two-core affinity. Example runs used FEW_SHOT=1 and one core after the first run reached 84.625°C. Example peaks were 71.25 and 74.625°C. Median local HTTP times include prompt evaluation with prefix caching, exclude server startup and are not controlled prompt-speed comparisons.
