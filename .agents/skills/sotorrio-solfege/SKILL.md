---
name: sotorrio-solfege
description: >-
  End-to-end pipeline, pitch-locking parameters, and QA rules for producing
  Fixed-Do 12-tone Sotorrio solfège Absolute Pitch vocal tracks using
  SoulX-Singer, Praat PSOLA note-centering, and high-quality 44.1 kHz
  accompaniments (Salamander C5 Grand Piano, Rolled Concert Harp, Spanish
  Classical Guitar). Use when adding, replacing, re-rendering, auditing, or
  reviewing Sotorrio solfège tracks or collections in this workspace.
---

# Sotorrio 12-Tone Absolute Pitch Pipeline

This repository (Python 3.10 `.venv`) produces
studio-grade vocal + accompaniment recordings for **Absolute Pitch (AP)**
ear training by associating each of the 12 chromatic pitch classes with a fixed
Italian-style Sotorrio syllable at exact **A=440.0 Hz 12-TET**.

## 1. Fixed-Do Sotorrio 12-Tone Syllable Table

Defined in `sotorrio/config.py` (never use French `/y/` or English rhotic `"Jer"`):

| Pitch Class | Note | Syllable | SoulX-Singer Phoneme | Consonant Pre-roll |
| :--- | :--- | :--- | :--- | :--- |
| 0 | C | **Do** | `yue_do1` | 25 ms |
| 1 | C# / Db | **Ga** | `en_G-AA1` | 25 ms |
| 2 | D | **Re** | `en_R-EH1` | 30 ms |
| 3 | D# / Eb | **Nu** | `en_N-UW1` | 30 ms |
| 4 | E | **Mi** | `en_M-IY1` | 30 ms |
| 5 | F | **Fa** | `en_F-AA1` | 35 ms |
| 6 | F# / Gb | **Ju** (*Zhoo*) | `en_ZH-UW1` | 35 ms |
| 7 | G | **Sol** (*So*) | `yue_so1` | 40 ms |
| 8 | G# / Ab | **Ki** | `en_K-IY1` | 30 ms |
| 9 | A | **La** | `en_L-AA1` | 30 ms |
| 10 | A# / Bb | **Pe** | `en_P-EH1` | 25 ms |
| 11 | B | **Tsi** | `en_T-S-IY1` | 45 ms |

## 2. End-to-End Track Workflow

### Step 1: Source Selection & Identity Verification
- **Preferred sources (0% mislabeling)**: MAESTRO human concert-pianist MIDIs, Mutopia LilyPond scores, and genuine Voice + Piano scores (e.g., MuseScore exports for Lieder & opera arias).
- **Never trust search slugs** (especially BitMidi): inspect internal MIDI metadata (`track_name`, `text`, `copyright`), deduplicate by note fingerprint, verify the opening melodic motif matches the real piece, and confirm instrumentation (reject drumkits/sitars/pop remixes on classical works and virtuosic Liszt fantasies when the target is an opera aria).
- Pick **cantabile** pieces; avoid rapid arpeggio etudes or tremolo pieces (e.g., Schubert Impromptu Op. 90/2 & 90/4, *Recuerdos de la Alhambra*).

### Step 2: Melody Extraction (`sotorrio/melody_extractor.py`)
- **Multi-track / Vocal-origin MIDIs (`dedicated_track`)**: Explicit vocal/lead/character tracks (`Vocal`, `Melody`, `Lead`, `Soprano/Alto/Tenor/Bass`, character names, GM programs `52–54`) receive `+12.0` priority with `coverage >= 0.15` so Flute/FX tracks never beat the vocal line.
- **Polyphonic piano MIDIs (`viterbi_polyphonic`)**: Uses CC64 sustain-pedal-aware Viterbi DP + arpeggio-valley suppression so rolling arpeggios do not hijack pedaled melody notes.
- **Cantabile Ornament Simplifier (`simplify_for_singing` in `sotorrio/render_maestro_salamander.py`)**:
  - **Apply ONLY to instrumental adaptations** (`res.mode != "dedicated_track"`): collapses piano trills/mordents to sustained principal notes, vocal-tacets rapid runs (`>=4` notes faster than ~5/sec), and drops `<130ms` grace notes.
  - **NEVER apply to vocal-origin scores** (`res.mode == "dedicated_track"`): preserve 100% of written vocal mordents and ornaments.

### Step 3: Principled Transposition & Phrase Octave Alignment
- Stay inside SoulX-Singer's verified **0%-collapse native ranges**:
  - `soprano`: `58–76` (18st) · `alto`: `53–75` (22st) · `tenor`: `48–70` (22st) · `bass`: `40–62` (22st).
  - Assign wide-range melodies (`>18st`) to `alto`, `tenor`, or `bass` rather than `soprano`.
- **Transposition**: Minimize total out-of-range duration (seconds) across `range(-36, 37)` — universal, zero ad-hoc per-song weights. Shift the backing MIDI by the congruent `mod-12` shift in `[-5, +6]` so the backing stays in a rich natural register in the exact same key.
- **Phrase-level uniform octave alignment**: Shift each phrase uniformly by `-24/-12/0/+12/+24` before synthesis and PSOLA so octave-up verses shift cleanly as whole phrases with zero mid-phrase octave jumps.

### Step 4: Bel Canto Synthesis & Natural-Vibrato PSOLA Pitch-Locking
- **Legato synthesis** (`sotorrio/render_midi_soulx.py` & `sotorrio/build_collection_100.py`):
  - `max_phrase_sec=18.0`, `rest_split_sec=0.65`, seamless intra-phrase legato bridge for gaps `<0.45s` (no `<SP>` token), `cfg=2.4`.
  - Pre-PSOLA glitch retry only on true pitch/octave glitches (`>110c`).
- **Studio note-centering** (`pitch_lock_phrase_psola` in `sotorrio/pitch_lock.py`):
  - Keep **`vibrato_keep=1.0`** + **25 ms Gaussian log-F0 legato glide** across voiced transitions.
  - Never flatten vibrato (e.g., `vibrato_keep=0.20` sounds robotic). Natural-vibrato centering achieves `~2–3c` median F0 error vs. exact A=440.0 Hz while sounding 100% human.

### Step 5: Backing Render & Mix (44,100 Hz)
- Always render all backings at **44,100 Hz** (FluidSynth `-r 44100`).
- **Keep the full untouched backing (including the top melodic line)** mixed at **`-2.0 dB`** relative to the vocal.
- **Approved instrument palette**:
  - **Salamander Yamaha C5 Grand Piano** (~80%+ of any album, including jazz standards; measured stretch tuning is only `±2c` in vocal range and `+5.3c` at C7 — keep as-is).
  - **Rolled Concert Harp** (`2.2s` sustain + `24ms` chord roll + hall reverb `room=0.84, level=0.52`).
  - **Spanish Classical Nylon Guitar**.

## 3. Core Commands

Render or re-render specific tracks from `collection_100/catalog_100.json`:
```bash
.venv/bin/python -m sotorrio.build_collection_100 --slugs <slug1> <slug2> --force
```

Render a range of catalog entries (resumable, skips existing FLACs unless `--force`):
```bash
.venv/bin/python -m sotorrio.build_collection_100 --start 0 --end 100
```

## 4. Verification & Reference

Before declaring any track or batch ready, run the preflight/audit checks and
follow the Review Lab loop documented in
[Audit, QA & Review Lab Reference](./references/audit-and-qa.md).
