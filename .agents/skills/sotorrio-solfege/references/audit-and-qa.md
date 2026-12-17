# Audit, QA & Review Lab Reference

## 1. Mandatory Pre-Publish Audit

Never assume a rendered track is good based solely on filename or median F0.
Run the workspace audit scripts and inspect the actual data:

```bash
.venv/bin/python -m sotorrio.qa_preflight
.venv/bin/python -m sotorrio.full_audit
.venv/bin/python -m sotorrio.deep_audit
```

### What Must Pass
1. **Identity & Content**:
   - Inspect internal MIDI track names, text events, and copyright strings.
   - Verify opening pitch/rhythm contour actually matches the named composition.
   - Confirm no duplicate note fingerprints across the catalog.
2. **Track Selection & Range**:
   - Confirm `dedicated_track` picked the actual vocal/melody track (not Flute, FX, or accompaniment).
   - Confirm `oct_shift` is reasonable (watch for tracks trapped by a high/low register or screechy vocal height).
   - Confirm zero mid-phrase octave folds (check `flagged_phrases` and note-to-note interval jumps).
3. **Pitch Accuracy (`collection_100/qa_report.json`)**:
   - Typical passing median F0 error: **`~1.5c – 4.0c`** (overall collection target `<= 3.0c`).
   - **Red flag `0.0c` median**: Indicates silent/unvoiced/broken extraction or empty vocal phrases — investigate immediately!
   - Check `p95_note_max_cents` and `worst_note_cents` for isolated synthesis glitches.
4. **Catalog Hygiene**:
   - Zero orphaned `.flac` files in `collection_100/tracks/` that are not in `collection_100/catalog_100.json`.
   - Backing distribution balanced (~80%+ Salamander Piano, sparse Harp & Nylon Guitar, 0 synthetic jazz guitar).

## 2. Review Lab Workflow

The interactive Review & Catalog web app (`sotorrio/review_server.py`) runs on
port `8787` (e.g. `http://localhost:8787/` or bound to a private interface):

```bash
.venv/bin/python -m sotorrio.review_server
```

- **Queue & Feedback files**:
  - `review_queue.json`: Items awaiting user review (each item has a Submit button that collapses & greys it out while remaining editable).
  - `review_feedback.json`: Saved user ratings and comments.
- **Close-the-loop rule**: Whenever the user gives feedback on a track, render the corrected version, audit it, and submit it back to the **To Review** queue before moving on.

## 3. Rejected Approaches (Do Not Revisit)

- **Flattened vibrato (`vibrato_keep=0.20`)**: Drops F0 error to ~0.85c but sounds robotic; always use `vibrato_keep=1.0`.
- **`HDEMUCS` vocal separation** on opera or pop recordings: Leaves vocal bleed on operatic vibrato and degrades audio fidelity.
- **FSBS Jazz Guitar SoundFont**: Sounds synthetic; use Salamander C5 Grand Piano for jazz standards instead.
- **Pianist Transformer**: Produces overly tenuto, unnatural piano phrasing.
- **Google Magenta MIDI-DDSP**: Low output volume and poor synthesis quality.
- **Real-audio DTW alignment on fast rubato piano**: Insufficient alignment accuracy on fast runs.
- **Ad-hoc climax transposition weights** (e.g., `10×` or `3×` top-note weighting): Over-weights piano cadenzas and drags melodies down an octave; always use principled duration-weighted out-of-range seconds.
- **Running `simplify_for_singing()` on vocal-origin scores**: Strips real written vocal mordents/ornaments.
- **Blind BitMidi search scraping**: Frequently returns completely unrelated pieces sharing a keyword.
