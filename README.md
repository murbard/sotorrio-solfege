# Sotorrio 12-Tone Solfège — Absolute Pitch Pipeline & Agent Skill

Studio-grade Fixed-Do 12-tone Italian Sotorrio solfège (`Do, Ga, Re, Nu, Mi, Fa, Ju, Sol, Ki, La, Pe, Tsi`) vocal + accompaniment pipeline for Absolute Pitch (AP) ear training at exact **A=440.0 Hz 12-TET**.

## Agent Skill

The Antigravity / agent skill lives at:

- [`.agents/skills/sotorrio-solfege/SKILL.md`](.agents/skills/sotorrio-solfege/SKILL.md)
- [`.agents/skills/sotorrio-solfege/references/audit-and-qa.md`](.agents/skills/sotorrio-solfege/references/audit-and-qa.md)

## Pipeline Architecture (`sotorrio/`)

### Core Vocal & Accompaniment Rendering
- `sotorrio/config.py` — Fixed-Do Italian Sotorrio 12-tone phoneme table and verified 0%-collapse SoulX-Singer SATB ranges.
- `sotorrio/melody_extractor.py` — Dedicated vocal/lead track detector + CC64 sustain-pedal-aware Viterbi DP with arpeggio-valley suppression.
- `sotorrio/render_maestro_salamander.py` — Cantabile ornament simplifier (`simplify_for_singing`, applied only to instrumental adaptations) and Salamander C5 Grand rendering.
- `sotorrio/render_midi_soulx.py` — Bel canto legato phrase synthesis (`max_phrase_sec=18.0`, `rest_split_sec=0.65`, `<0.45s` bridge, `cfg=2.4`) and phrase-level uniform octave alignment.
- `sotorrio/pitch_lock.py` — Natural-vibrato Praat PSOLA note-centering (`vibrato_keep=1.0` + 25 ms Gaussian log-F0 legato glide) to exact A=440.0 Hz 12-TET (`~2–3c` median F0 error).
- `sotorrio/build_collection_100.py` — Resumable batch renderer with principled duration-weighted transposition (`range(-36, 37)`) + congruent `mod-12` backing shift, 44.1 kHz mixing, and per-track F0 QA reporting.

### Auditing & Review Lab
- `sotorrio/qa_preflight.py` — Preflight metadata, track, and range audit.
- `sotorrio/full_audit.py` — Full catalog F0 accuracy and anomaly audit.
- `sotorrio/deep_audit.py` — Multi-track selection and mid-phrase octave-fold audit.
- `sotorrio/review_server.py` — Lightweight audio Review Lab & Catalog web app (`REVIEW_HOST=127.0.0.1 REVIEW_PORT=8787`).
- `sotorrio/PIPELINE_CHECKLIST.md` — Permanent QA checklist & lessons learned.

### 88-Key SoundFont Builder (`SotorrioSolfege.sf2`)
- `sotorrio/prepare_prompts.py`, `sotorrio/synth_voices.py`, `sotorrio/mastering.py`, `sotorrio/sf2_builder.py`, `sotorrio/build_soundfont.py` — Synthesizes, masters, loops, and packages a spec-compliant SoundFont 2.01 (`.sf2`) vocal instrument.

## Quick Start

Requires Python 3.10+, `fluidsynth`, `sox`, `ffmpeg`, a local checkout of `SoulX-Singer`, and high-quality SF2 soundfonts (e.g., Salamander C5 Grand Piano, FreePats Concert Harp, Spanish Classical Guitar).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Render specific catalog tracks
.venv/bin/python -m sotorrio.build_collection_100 --slugs <slug1> <slug2> --force

# Run QA audits
.venv/bin/python -m sotorrio.qa_preflight
.venv/bin/python -m sotorrio.full_audit
.venv/bin/python -m sotorrio.deep_audit

# Launch the local Review Lab web UI (default http://127.0.0.1:8787/)
.venv/bin/python -m sotorrio.review_server
```
