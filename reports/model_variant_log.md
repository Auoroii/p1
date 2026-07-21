# Model variant log

## 2026-07-16: compact regularized head

Purpose: test whether reducing the post-WavLM head capacity improves validation/test generalization on K-EmoCon. This variant preserves the regularized C setup: frozen WavLM, no noise conditioning/FiLM, no auxiliary noise or SNR loss, dropout 0.3, weight decay 1e-3, and validation Macro-F1 early stopping.

| Component | Regularized baseline | Compact variant |
|---|---:|---:|
| Emotion feature blocks | 4 (`[3, 6, 9, 12]`) | 2 (`[6, 12]`) |
| Post-block feature width | 256 | 128 |
| Layer-fusion hidden width | 128 | 64 |
| Joint classifier hidden width | 128 | 64 |

Run configurations:

- `configs/kemocon_wavlm_compact_regularized_clean.yaml`
- `configs/kemocon_wavlm_compact_regularized_noisy.yaml`

Expected output directories:

- `checkpoints/kemocon_wavlm_segment_full_compact_regularized_clean`
- `checkpoints/kemocon_wavlm_segment_full_compact_regularized_noisy`

## Reverting

No existing configuration was modified. To return to the previous regularized model, use:

- `configs/kemocon_wavlm_regularized_clean.yaml`
- `configs/kemocon_wavlm_regularized_noisy.yaml`

The model defaults also retain the original full-head dimensions (`emotion_layers=[3, 6, 9, 12]`, post hidden width 256, fusion hidden width 128, classifier hidden width 128) whenever the new fields are omitted.
