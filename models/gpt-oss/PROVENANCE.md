# Provenance

Development repository: `chipletyard-case-study` `main` @ `cbbe906` plus working-tree files (2026-11-18), `tools/`.

| Here | Came from | Changes |
|---|---|---|
| `pack_gptoss.py`, `pack_blob.py`, `gos_numpy_ref.py` | `tools/` (committed) | none |
| `pack_gptoss_model.py`, `make_chat_tokens.py` | `tools/` (untracked) | `make_chat_tokens.py`: new `--date` option (default 2026-11-10) that pins the chat template's date. Without it the prompt tokens depend on the day the script runs |
| `dump_gptoss.py` | `tools/` (modified in the working tree) | the `--text` default is relative to this directory |
| `README.md` | new, from the rebuild steps in `e2e-study/README.md` | |

`pack_blob.py` is the TinyStories blob packer. It is included only because `pack_gptoss.py` imports its Q8_0
packing, chunking and TP-split helpers.
