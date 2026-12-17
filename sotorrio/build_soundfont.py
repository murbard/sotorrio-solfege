"""Assemble mastered Sotorrio vocal samples into a multi-preset SoundFont 2 (.sf2).

Creates 4 musical presets in Bank 0 covering all 88 piano keys (A0..C8):
  - Preset 0: Sotorrio SATB       (Full-range Bass -> Tenor -> Alto -> Soprano, 2 vel layers)
  - Preset 1: Sotorrio Solo Fem   (Warm Alto -> Lyric Soprano, 2 vel layers)
  - Preset 2: Sotorrio Solo Male  (Deep Bass -> Expressive Tenor, 2 vel layers)
  - Preset 3: Sotorrio Soft Choir (True stereo multi-take SATB ensemble)
"""

import math
import os
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from sotorrio.config import (
    PIANO_MAX_MIDI,
    PIANO_MIN_MIDI,
    SAMPLE_RATE,
    SATB_SPLIT_POINTS,
    SYLLABLE_BY_PC,
    VOICE_NATIVE_RANGES,
    midi_to_hz,
)
from sotorrio.mastering import (
    MasteredSample,
    extend_pitch_formant_preserving,
    master_sample,
    measure_median_f0,
)
from sotorrio.sf2_builder import (
    GEN_ATTACK_VOL_ENV,
    GEN_CHORUS_EFFECTS_SEND,
    GEN_DELAY_VIB_LFO,
    GEN_FINE_TUNE,
    GEN_FREQ_VIB_LFO,
    GEN_INITIAL_ATTENUATION,
    GEN_INITIAL_FILTER_FC,
    GEN_INSTRUMENT,
    GEN_KEY_RANGE,
    GEN_OVERRIDING_ROOT_KEY,
    GEN_PAN,
    GEN_RELEASE_VOL_ENV,
    GEN_REVERB_EFFECTS_SEND,
    GEN_SAMPLE_ID,
    GEN_SAMPLE_MODES,
    GEN_VEL_RANGE,
    GEN_VIB_LFO_TO_PITCH,
    SF2Builder,
    SF2Instrument,
    SF2Preset,
    SF2Sample,
    SF2Zone,
    hz_to_cents,
    range_to_word,
    sec_to_timecents,
)

RAW_DIR = "work/raw"
OUT_SF2 = "SotorrioSolfege.sf2"


def load_raw_note(voice: str, take: int, midi_note: int) -> np.ndarray:
    syl = SYLLABLE_BY_PC[midi_note % 12].name
    path = os.path.join(RAW_DIR, f"{voice}_t{take}", f"midi_{midi_note:03d}_{syl}.wav")
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    assert sr == SAMPLE_RATE, f"Expected {SAMPLE_RATE} Hz, got {sr} in {path}"
    return y


def find_octave_source(voice: str, target_midi: int) -> int:
    """Find the closest native MIDI note with the SAME pitch class (same Sotorrio syllable!)."""
    lo, hi = VOICE_NATIVE_RANGES[voice]
    if lo <= target_midi <= hi:
        return target_midi
    pc = target_midi % 12
    # Candidate notes in [lo, hi] with same pitch class
    cands = [m for m in range(lo, hi + 1) if m % 12 == pc]
    if not cands:
        raise ValueError(f"No native note for pitch class {pc} in {voice} range [{lo}, {hi}]")
    return min(cands, key=lambda m: abs(m - target_midi))


def pick_best_take(voice: str, src_midi: int) -> int:
    """Compare take 0 and take 1 for pitch accuracy & healthy RMS; return best take index."""
    expected_hz = midi_to_hz(src_midi)
    best_take = 0
    best_err = 1e9
    for take in (0, 1):
        y = load_raw_note(voice, take, src_midi)
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
        if rms < 0.005:
            continue
        f0 = measure_median_f0(y, expected_hz, SAMPLE_RATE)
        err = abs(1200.0 * math.log2(max(1e-3, f0) / expected_hz))
        if err < best_err:
            best_err = err
            best_take = take
    return best_take


class SamplePool:
    """Caches mastered SF2 samples so presets share PCM data cleanly."""

    def __init__(self, builder: SF2Builder):
        self.builder = builder
        self._cache: Dict[Tuple[str, int, int, bool], Tuple[int, MasteredSample]] = {}
        self._best_take_cache: Dict[Tuple[str, int], int] = {}

    def best_take(self, voice: str, src_midi: int) -> int:
        key = (voice, src_midi)
        if key not in self._best_take_cache:
            self._best_take_cache[key] = pick_best_take(voice, src_midi)
        return self._best_take_cache[key]

    def get_sample(self, voice: str, take: int, target_midi: int, soft: bool = False) -> Tuple[int, MasteredSample]:
        key = (voice, take, target_midi, soft)
        if key in self._cache:
            return self._cache[key]

        src_midi = find_octave_source(voice, target_midi)
        raw = load_raw_note(voice, take, src_midi)
        if src_midi != target_midi:
            raw = extend_pitch_formant_preserving(raw, src_midi, target_midi, SAMPLE_RATE)

        ms = master_sample(raw, target_midi, sr=SAMPLE_RATE, soft_layer=soft)

        syl = SYLLABLE_BY_PC[target_midi % 12].name
        tag = "s" if soft else "f"
        v_short = voice[:3]
        sname = f"{v_short}{take}_{target_midi:03d}_{syl}_{tag}"

        sf2_samp = SF2Sample(
            name=sname,
            data=ms.audio_int16,
            sample_rate=ms.sample_rate,
            original_pitch=target_midi,
            pitch_correction=ms.fine_tune_cents,
            loop_start=ms.loop_start,
            loop_end=ms.loop_end,
            sample_link=0,
            sample_type=1,  # mono
        )
        sid = self.builder.add_sample(sf2_samp)
        self._cache[key] = (sid, ms)
        return sid, ms


def _voice_for_satb(midi: int) -> str:
    if midi <= SATB_SPLIT_POINTS["bass_max"]:
        return "bass"
    if midi <= SATB_SPLIT_POINTS["tenor_max"]:
        return "tenor"
    if midi <= SATB_SPLIT_POINTS["alto_max"]:
        return "alto"
    return "soprano"


def _voice_for_solo_female(midi: int) -> str:
    # Single consistent female singer across all 88 keys (no mid-melody voice switch!)
    return "soprano"


def _voice_for_solo_male(midi: int) -> str:
    # Single consistent male singer across all 88 keys (no mid-melody voice switch!)
    return "tenor"


def _build_solo_instrument(
    pool: SamplePool,
    inst_name: str,
    voice_fn,
    vib_delay_s: float = 0.42,
    vib_freq_hz: float = 5.4,
    vib_cents: int = 12,
    reverb_send: int = 180,
) -> SF2Instrument:
    """Build an 88-key 2-velocity-layer solo/SATB instrument."""
    global_zone = SF2Zone(
        generators=[
            (GEN_RELEASE_VOL_ENV, sec_to_timecents(0.20)),
            (GEN_DELAY_VIB_LFO, sec_to_timecents(vib_delay_s)),
            (GEN_FREQ_VIB_LFO, hz_to_cents(vib_freq_hz)),
            (GEN_VIB_LFO_TO_PITCH, vib_cents),
            (GEN_REVERB_EFFECTS_SEND, reverb_send),
            (GEN_CHORUS_EFFECTS_SEND, 40),
        ]
    )

    zones: List[SF2Zone] = []
    for midi in range(PIANO_MIN_MIDI, PIANO_MAX_MIDI + 1):
        voice = voice_fn(midi)
        src_midi = find_octave_source(voice, midi)
        take = pool.best_take(voice, src_midi)

        # Layer 1: Soft / Expressive (vel 1..78)
        sid_soft, _ = pool.get_sample(voice, take, midi, soft=True)
        # Layer 2: Full / Projecting (vel 79..127)
        sid_full, _ = pool.get_sample(voice, take, midi, soft=False)

        # Subtle register brightness compensation for extreme treble so C7-C8 stays silky
        fc_soft = 3200.0 if midi < 88 else 4500.0
        fc_full = 10500.0 if midi < 92 else 8000.0

        # Soft zone (pp - mp)
        zones.append(
            SF2Zone(
                generators=[
                    (GEN_KEY_RANGE, range_to_word(midi, midi)),
                    (GEN_VEL_RANGE, range_to_word(1, 78)),
                    (GEN_ATTACK_VOL_ENV, sec_to_timecents(0.018)),
                    (GEN_INITIAL_FILTER_FC, hz_to_cents(fc_soft)),
                    (GEN_INITIAL_ATTENUATION, 25),  # +2.5 dB softer than full
                    (GEN_OVERRIDING_ROOT_KEY, midi),
                    (GEN_SAMPLE_MODES, 3),          # loop sustain + release
                    (GEN_SAMPLE_ID, sid_soft),
                ]
            )
        )

        # Full zone (mf - ff)
        zones.append(
            SF2Zone(
                generators=[
                    (GEN_KEY_RANGE, range_to_word(midi, midi)),
                    (GEN_VEL_RANGE, range_to_word(79, 127)),
                    (GEN_ATTACK_VOL_ENV, sec_to_timecents(0.008)),
                    (GEN_INITIAL_FILTER_FC, hz_to_cents(fc_full)),
                    (GEN_INITIAL_ATTENUATION, 0),
                    (GEN_OVERRIDING_ROOT_KEY, midi),
                    (GEN_SAMPLE_MODES, 3),
                    (GEN_SAMPLE_ID, sid_full),
                ]
            )
        )

    return SF2Instrument(name=inst_name, global_zone=global_zone, zones=zones)


def _build_choir_instrument(pool: SamplePool) -> SF2Instrument:
    """Build a lush true-stereo multi-take Soft Choir instrument across all 88 keys."""
    global_zone = SF2Zone(
        generators=[
            (GEN_ATTACK_VOL_ENV, sec_to_timecents(0.032)),
            (GEN_RELEASE_VOL_ENV, sec_to_timecents(0.36)),
            (GEN_INITIAL_FILTER_FC, hz_to_cents(6500.0)),
            (GEN_DELAY_VIB_LFO, sec_to_timecents(0.48)),
            (GEN_FREQ_VIB_LFO, hz_to_cents(5.0)),
            (GEN_VIB_LFO_TO_PITCH, 8),
            (GEN_REVERB_EFFECTS_SEND, 320),
            (GEN_CHORUS_EFFECTS_SEND, 220),
        ]
    )

    zones: List[SF2Zone] = []
    for midi in range(PIANO_MIN_MIDI, PIANO_MAX_MIDI + 1):
        voice = _voice_for_satb(midi)
        # True stereo layering: Take 0 panned left (-230), Take 1 panned right (+230)
        # with gentle +/- 4 cents organic ensemble spread
        sid_l, _ = pool.get_sample(voice, 0, midi, soft=True)
        sid_r, _ = pool.get_sample(voice, 1, midi, soft=True)

        zones.append(
            SF2Zone(
                generators=[
                    (GEN_KEY_RANGE, range_to_word(midi, midi)),
                    (GEN_VEL_RANGE, range_to_word(1, 127)),
                    (GEN_PAN, -230),
                    (GEN_FINE_TUNE, -4),
                    (GEN_INITIAL_ATTENUATION, 35),
                    (GEN_OVERRIDING_ROOT_KEY, midi),
                    (GEN_SAMPLE_MODES, 3),
                    (GEN_SAMPLE_ID, sid_l),
                ]
            )
        )
        zones.append(
            SF2Zone(
                generators=[
                    (GEN_KEY_RANGE, range_to_word(midi, midi)),
                    (GEN_VEL_RANGE, range_to_word(1, 127)),
                    (GEN_PAN, 230),
                    (GEN_FINE_TUNE, 4),
                    (GEN_INITIAL_ATTENUATION, 35),
                    (GEN_OVERRIDING_ROOT_KEY, midi),
                    (GEN_SAMPLE_MODES, 3),
                    (GEN_SAMPLE_ID, sid_r),
                ]
            )
        )

    return SF2Instrument(name="SotorrioChoir", global_zone=global_zone, zones=zones)


def main():
    builder = SF2Builder(
        name="Sotorrio Solfege",
        author="Antigravity Audio Lab",
        comment=(
            "Human neural-synthesized Sotorrio 12-tone solfege "
            "(Do, Ga, Re, Nu, Mi, Fa, Jer, Sol, Ki, La, Pe, Tsi) "
            "covering all 88 piano keys (A0-C8) with SATB, Solo Female, "
            "Solo Male, and Soft Choir presets."
        ),
    )
    pool = SamplePool(builder)

    print("Building Preset 0: Sotorrio SATB (88 keys, 2 velocity layers)...")
    inst_satb = _build_solo_instrument(
        pool, "SotorrioSATB", _voice_for_satb,
        vib_delay_s=0.42, vib_freq_hz=5.4, vib_cents=12, reverb_send=180,
    )
    idx_satb = builder.add_instrument(inst_satb)
    builder.add_preset(
        SF2Preset(
            name="Sotorrio SATB",
            preset=0,
            bank=0,
            zones=[SF2Zone(generators=[(GEN_INSTRUMENT, idx_satb)])],
        )
    )

    print("Building Preset 1: Sotorrio Solo Fem (88 keys, 2 velocity layers)...")
    inst_fem = _build_solo_instrument(
        pool, "SotorrioSoloFem", _voice_for_solo_female,
        vib_delay_s=0.40, vib_freq_hz=5.5, vib_cents=14, reverb_send=160,
    )
    idx_fem = builder.add_instrument(inst_fem)
    builder.add_preset(
        SF2Preset(
            name="Sotorrio Solo Fem",
            preset=1,
            bank=0,
            zones=[SF2Zone(generators=[(GEN_INSTRUMENT, idx_fem)])],
        )
    )

    print("Building Preset 2: Sotorrio Solo Male (88 keys, 2 velocity layers)...")
    inst_male = _build_solo_instrument(
        pool, "SotorrioSoloMale", _voice_for_solo_male,
        vib_delay_s=0.45, vib_freq_hz=5.2, vib_cents=11, reverb_send=160,
    )
    idx_male = builder.add_instrument(inst_male)
    builder.add_preset(
        SF2Preset(
            name="Sotorrio Solo Male",
            preset=2,
            bank=0,
            zones=[SF2Zone(generators=[(GEN_INSTRUMENT, idx_male)])],
        )
    )

    print("Building Preset 3: Sotorrio Soft Choir (88 keys, stereo dual-take)...")
    inst_choir = _build_choir_instrument(pool)
    idx_choir = builder.add_instrument(inst_choir)
    builder.add_preset(
        SF2Preset(
            name="Sotorrio Soft Choir",
            preset=3,
            bank=0,
            zones=[SF2Zone(generators=[(GEN_INSTRUMENT, idx_choir)])],
        )
    )

    print(f"Writing {OUT_SF2} ({len(builder.samples)} unique mastered samples)...")
    builder.write(OUT_SF2)
    size_mb = os.path.getsize(OUT_SF2) / (1024 * 1024)
    print(f"DONE! Wrote {OUT_SF2} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
