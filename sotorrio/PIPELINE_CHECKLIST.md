# Sotorrio Absolute Pitch Pipeline — Permanent QA Checklist & Rules

Every track added to a collection MUST pass all checks below before rendering or publishing to the Review Lab.

---

## 1. Source & Piece Identity (Never Trust Search Slugs)
- **Inspect internal MIDI metadata** (`track_name`, `text`, `copyright`, duration, instrumentation) before accepting any downloaded MIDI.
- **Deduplicate by content hash / note fingerprint** across the catalog (catches duplicate MIDIs like *Amazing Grace* / *Greensleeves* returned for unrelated queries).
- **Reject wrong arrangements**:
  - No drumkits / sitars / pop remixes on classical/opera pieces.
  - No virtuosic Liszt piano fantasies when the target is an opera aria.
  - Prefer **genuine Voice + Piano scores** (Mutopia, MuseScore, dedicated vocal tracks) for Lieder and opera arias rather than extracting from solo-piano transcriptions (e.g., Schumann *Widmung*, Schubert *Ständchen*).
- **Real audio (if ever used)**: Prefer official studio recordings over live performances; trim leading/trailing silence/applause; micro-tune to exact A=440.0 Hz; do NOT use `HDEMUCS` on operatic soprano vibrato or when vocal bleed remains.

## 2. Melody Extraction & Track Selection
- **Multi-track MIDIs**: Inspect all track names, GM programs, and pitch ranges. Prioritize explicit vocal/character tracks (`Vocal`, `Lead`, `Soprano/Alto/Tenor/Bass`, character names like `Escamillo`, `Almirena`, `Serse`, GM programs `52–54`) — never blindly pick Track 0 (`Flute`) or FX tracks (`prog=100`).
- **Polyphonic piano MIDIs**:
  - Use **CC64 sustain-pedal-aware Viterbi** + arpeggio-valley suppression (prevents arpeggio leakage under pedaled melody notes, e.g., Schubert Op. 90/3).
  - For middle-voice / thumb-melody works (e.g., Liszt *Liebestraum No. 3*), use velocity/sustain voicing rather than assuming top pitch = melody.
- **Cantabile Ornament Simplifier (instrumental adaptations ONLY)**: Collapse piano trills/mordents to sustained principal note and vocal-tacet rapid piano cadenza runs (`≥4` notes faster than ~5/sec). **Do NOT apply to pieces originally written to be sung (`dedicated_track` opera/vocal lines)** — preserve every written vocal mordent and ornament intact!

## 3. Principled Range & Transposition
- Stay strictly inside SoulX-Singer's verified 0%-collapse ranges:
  - `soprano`: `58–76` · `alto`: `53–75` · `tenor`: `48–70` · `bass`: `40–62`
- **Optimize transposition by minimizing total out-of-range duration (seconds)** — universal, zero ad-hoc per-song weights.
- Transpose the backing MIDI by the congruent `mod-12` shift in `[-5, +6]` so the backing instrument stays in a rich natural register in the exact same key.

## 4. Vocal Synthesis, Legato & Exact A=440.0 Hz Pitch Discipline
- **Fixed-do Italian Sotorrio syllables**: `Do, Ga, Re, Nu, Mi, Fa, Zhoo, So, Ki, La, Pe, Tsi` (`yue_do1`, `yue_so1`, `en_ZH-UW1`, never French `/y/` or English rhotic `"Jer"`).
- **Syrupy bel canto legato**: `max_phrase_sec=18.0`, `rest_split_sec=0.65s`, seamless intra-phrase legato bridge for gaps `<0.45s`, `cfg=2.4`.
- **Natural-vibrato PSOLA pitch-centering (`vibrato_keep=1.0` + 25ms legato glide)**:
  - Never flatten vibrato (`vibrato_keep=0.20` sounds robotic).
  - Center every note's median F0 onto exact A=440.0 Hz (`~2–3c` median error).
- **Pre-PSOLA glitch retry**: Retry only true pitch/octave glitches (`>110c`).

## 5. Backing Mix & Sample Rate
- Always render all backings at **44,100 Hz** (FluidSynth `-r 44100`).
- **Keep full backing including the top melodic line** at **`-2.0 dB`** relative to vocal.
- **Concert Harp**: `2.2s` sustain + `24ms` chord roll + lush hall reverb (`room=0.84, level=0.52`).
- **Avoid**: Pianist Transformer, MIDI-DDSP, basic GM guitar/harp, FSBS Jazz Guitar (sounds synthetic — use Salamander C5 Grand Piano for jazz standards!), tremolo pieces (*Recuerdos de la Alhambra*).

## 6. Review & Iteration Discipline
- **Audit before presenting**: Check F0 stats and listen to audio previews before marking any test track ready.
- **Close the loop on feedback**: Whenever the user gives feedback on a track, render the corrected version and submit it directly to the **To Review** queue before moving on.
