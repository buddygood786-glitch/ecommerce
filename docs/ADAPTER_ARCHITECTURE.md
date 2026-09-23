> Historical document. For the implementation as of 2026-09-10, see [CURRENT_STATUS.md](CURRENT_STATUS.md) and the [root README](../README.md). Model deployment claims below must not be assumed to describe this checkout.

# PromoterX task-specialized LoRA adapters

PromoterX registers four independent LoRA adapters over one frozen base model:

1. Product title and copywriting
2. Customer review summarization
3. Purchase preference prediction
4. Recommendation explanation

The adapter definitions live in `src/promoterx/adapters/configs/`. All four are
currently marked `planned` and have no weights. The router rejects activation
until an adapter is trained, evaluated, assigned a weights path, and marked
`ready`; this prevents an empty configuration from being mistaken for a trained
adapter.

The initial LoRA hyperparameters are experiment defaults, not validated final
settings. Before training, obtain and lock the original Hugging Face checkpoint,
verify its module names, finalize task-specific datasets and held-out baselines,
and record the exact model and processor revisions. The existing GGUF checkpoint
remains the local inference artifact and is not the training source.

Run the registry checks from the repository root:

```powershell
python -m unittest tests.test_adapter_registry
```
