# Masked context gate

Keep offline. A frozen quantized MiniLM encoder and a ridge classifier trained on 20 clean contexts correctly classified 30/32 manually authored sentences containing eight held-out terms. All 16 ordinary uses were preserved. Docker and Unity each had one missed technical use. This is a development set authored by the implementer, with known span boundaries and no recognition noise.

The single-core Lenovo test took 1.75 ms median and 2.09 ms p95 per clean decision including tokenization, excluding model loading. The acceptance threshold is the maximum negative score in leave-one-term-out training folds, floored at zero. The alternative veto policy used the lowest held-out positive score capped at zero. Both resolved to zero. Repeating the fit produced byte-identical JSON.

On the 24 archived audio decodes, the gate rejected the incorrect TypeScript edit in the near-negative set. It also rejected the valid TypeScript and WebSocket edits there. The original decoder had already misheard “type script” as “type scrape”. Preserving that text did not repair it. Total edits increased from 53 to 55 over 269 words. Missing identifiers increased from 1 to 3 out of 7. All four original dev1 recoveries survived. Only seven proposed changes were tested. No live user audio, microphone timing or peer benefits were measured.

## Reproduction

Use Python 3.13, numpy 2.5.5, onnxruntime 1.32.0 and tokenizers 1.0.0. Put tokenizer.json and onnx/model_quint8_avx2.onnx from [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) directly under MODEL_DIR. The encoder checks both file hashes. Use the fusion replay outputs and keep the original logs intact.

    export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    python context_gate.py train MODEL_DIR weights.json
    python context_gate.py test MODEL_DIR weights.json
    mkdir -p gated
    cp DIR/refs.jsonl gated/
    python context_replay.py MODEL_DIR weights.json DIR/fused.jsonl > gated/fused.jsonl
    python fusion_score.py gated

The gated file places accepted text in the fused field for the existing scorer. CPU accounting there covers the original decoder only. The context gate sees only the raw surrounding words, with the proposed span masked. Test a classifier trained on noisy contexts and paired acoustic evidence before reconsidering deployment.
