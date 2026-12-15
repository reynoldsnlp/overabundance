"""Entry point placeholder.

Main analysis (classifier probes; see METHODS_REVIEW.md):

- `uv run run_probes.py --model bert-base-uncased` (also ModernBERT, GlossBERT,
  and `random:bert-base-uncased` as an untrained baseline)
- `uv run summarize_probes.py`

Embedding caches and visualizations (older clustering pipeline):

- `uv run run_bert_base_uncased_legacy.py`, `run_modernbert.py`,
  `run_glossbert.py`, `run_qwen.py`

All scripts share the logic in `overabundance_common.py`.
"""


def main() -> None:
    print(__doc__.strip())


if __name__ == "__main__":
    main()
