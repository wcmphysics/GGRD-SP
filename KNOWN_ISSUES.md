# Known Issues

<!-- Template record (replace or copy for new entries) -->

### [HIGH] Memory spike when processing batches > 10k rows
- **Affected:** `src/pipeline/batch.py` (v1.1.0)
- **Symptom:** Process exceeds 16GB RAM and crashes with `MemoryError`.
- **Expected:** Memory usage stays under 4GB via chunked streaming.
- **Reproduce:** Run `python main.py --batch-size 15000` on sample dataset.
- **Workaround:** Cap `--batch-size` at `5000` until generator refactor is complete.
