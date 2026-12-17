"""Configuration for Sotorrio 12-tone solfege vocal pipeline & SoundFont generation."""

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Full 88-key piano MIDI range: A0 (21) to C8 (108)
PIANO_MIN_MIDI = 21   # A0 (27.50 Hz)
PIANO_MAX_MIDI = 108  # C8 (4186.01 Hz)

SAMPLE_RATE = 24000   # Native SoulX-Singer sample rate (12 kHz Nyquist, ideal for voice)

@dataclass(frozen=True)
class SotorrioSyllable:
    pitch_class: int        # 0=C .. 11=B
    name: str               # Canonical Sotorrio syllable
    note_name: str          # Musical pitch class name
    # SoulX-Singer ARPABET phoneme sequence (pure Italian-style open vowels)
    phoneme: str
    # Target consonant pre-roll in ms (used for rhythmic alignment)
    consonant_ms: float


# Pure Italian-style open vowels for Sotorrio 12-tone solfege:
# C=Do, C#=Ga, D=Re, D#=Nu, E=Mi, F=Fa, F#=Jer, G=Sol(So), G#=Ki, A=La, A#=Pe, B=Tsi
SOTORRIO_SYLLABLES: List[SotorrioSyllable] = [
    SotorrioSyllable(0,  "Do",  "C",  "yue_do1",    25.0),
    SotorrioSyllable(1,  "Ga",  "C#", "en_G-AA1",   25.0),
    SotorrioSyllable(2,  "Re",  "D",  "en_R-EH1",   30.0),
    SotorrioSyllable(3,  "Nu",  "D#", "en_N-UW1",   30.0),
    SotorrioSyllable(4,  "Mi",  "E",  "en_M-IY1",   30.0),
    SotorrioSyllable(5,  "Fa",  "F",  "en_F-AA1",   35.0),
    SotorrioSyllable(6,  "Ju",  "F#", "en_ZH-UW1",  35.0),
    SotorrioSyllable(7,  "Sol", "G",  "yue_so1",    40.0),
    SotorrioSyllable(8,  "Ki",  "G#", "en_K-IY1",   30.0),
    SotorrioSyllable(9,  "La",  "A",  "en_L-AA1",   30.0),
    SotorrioSyllable(10, "Pe",  "A#", "en_P-EH1",   25.0),
    SotorrioSyllable(11, "Tsi", "B",  "en_T-S-IY1", 45.0),
]

SYLLABLE_BY_PC: Dict[int, SotorrioSyllable] = {
    s.pitch_class: s for s in SOTORRIO_SYLLABLES
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


# Native synthesis ranges (MIDI note numbers) verified to have 0% octave collapse
# in SoulX-Singer. Above E5 (MIDI 76), SoulX-Singer's score encoder drops octaves,
# so we strictly cap native soprano synthesis at E5 and extend cleanly above E5.
VOICE_NATIVE_RANGES: Dict[str, Tuple[int, int]] = {
    "bass":    (40, 62),  # E2 - D4 (0% pitch error)
    "tenor":   (48, 70),  # C3 - A#4 (0% pitch error)
    "alto":    (53, 75),  # F3 - D#5 (0% pitch error)
    "soprano": (60, 76),  # C4 - E5 (0% pitch error)
}

# Primary SATB assignment per MIDI note (with smooth register handoffs at musical passaggi)
# Below 40 -> extended from bass; above 84 -> extended from soprano.
SATB_SPLIT_POINTS = {
    "bass_max": 51,     # A0(21) .. D#3(51) -> Bass
    "tenor_max": 59,    # E3(52) .. B3(59)  -> Tenor
    "alto_max": 68,     # C4(60) .. G#4(68) -> Alto
    # A4(69) .. C8(108) -> Soprano
}

# Verified 0%-collapse pitch bounds used for vocal transposition & phrase alignment
PITCH_BOUNDS: Dict[str, Tuple[int, int]] = {
    "soprano": (58, 76),
    "alto":    (53, 75),
    "tenor":   (48, 70),
    "bass":    (40, 62),
}

# SoundFont paths (override via environment variables for custom installations)
SALAMANDER_SF2: str = os.environ.get(
    "SOTORRIO_SALAMANDER_SF2",
    "work/piano_sf2/SalamanderGrandPiano-SF2-V3+20200602/SalamanderGrandPiano-V3+20200602.sf2",
)
CONCERT_HARP_SF2: str = os.environ.get(
    "SOTORRIO_CONCERT_HARP_SF2",
    "work/sf2_instruments/ConcertHarp-SF2-20200702/ConcertHarp-20200702.sf2",
)
NYLON_GUITAR_SF2: str = os.environ.get(
    "SOTORRIO_NYLON_GUITAR_SF2",
    "work/sf2_instruments/SpanishClassicalGuitar-SF2-20190618/SpanishClassicalGuitar-20190618.sf2",
)
FLUID_GM_SF2: str = os.environ.get(
    "SOTORRIO_FLUID_GM_SF2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
)

DEDICATED_SF2: Dict[str, Tuple[str, int, float, float]] = {
    "nylon_guitar": (NYLON_GUITAR_SF2, 0, 0.72, 0.55),
    "concert_harp": (CONCERT_HARP_SF2, 0, 0.75, 0.75),
    "harpsichord":  (FLUID_GM_SF2, 6, 0.60, 0.45),
    "strings":      (FLUID_GM_SF2, 48, 0.55, 0.78),
}
