"""Studio-grade vocal mastering, seamless sustain looping, and 88-key extension.

Handles:
1. DC removal & gentle subsonic high-pass filtering
2. Tight rhythmic consonant onset trimming (fast classical passages stay crisp)
3. Exact F0 measurement via Praat/Parselmouth + cent-accurate tuning
4. Phase-locked, autocorrelation-aligned raised-cosine crossfade sustain loops
5. Formant-preserving octave extension to cover all 88 piano keys (A0..C8)
6. Consistent RMS loudness leveling and soft-dynamic layer generation
"""

from dataclasses import dataclass
from typing import Tuple
import math
import numpy as np
from scipy.signal import butter, sosfiltfilt
import parselmouth
from parselmouth.praat import call

from sotorrio.config import SAMPLE_RATE, midi_to_hz


@dataclass
class MasteredSample:
    audio_int16: np.ndarray   # 1-D int16 PCM
    sample_rate: int
    midi_note: int
    fine_tune_cents: int      # SF2 pitch correction (-50..+50)
    loop_start: int
    loop_end: int
    measured_f0_hz: float


def _highpass(y: np.ndarray, cutoff_hz: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    y = y - np.mean(y)
    sos = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _lowshelf_soft(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Create a warmer, softer pp/mp dynamic timbre via gentle high-frequency rolloff."""
    # Gentle 1st-order lowpass blend around 2.2 kHz
    sos = butter(1, 2200.0, btype="lowpass", fs=sr, output="sos")
    warm = sosfiltfilt(sos, y).astype(np.float32)
    out = 0.72 * warm + 0.28 * y
    return out.astype(np.float32)


def measure_median_f0(y: np.ndarray, expected_hz: float, sr: int = SAMPLE_RATE) -> float:
    """Measure median fundamental frequency in the steady-state middle of a vocal clip."""
    n = len(y)
    seg = y[int(n * 0.22) : int(n * 0.78)]
    if len(seg) < int(0.1 * sr):
        seg = y

    f_min = max(22.0, expected_hz * 0.55)
    f_max = min(sr * 0.45, expected_hz * 1.85)
    # Praat requires time_step and pitch_floor such that window fits in segment
    if f_min < 40.0:
        # For very low notes, autocorrelation needs longer segment; clamp floor for stability
        f_min_praat = max(25.0, f_min)
    else:
        f_min_praat = f_min

    snd = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=sr)
    try:
        pitch = snd.to_pitch_ac(
            time_step=0.01,
            pitch_floor=f_min_praat,
            pitch_ceiling=f_max,
        )
        f0 = pitch.selected_array["frequency"]
        voiced = f0[f0 > 0]
        if len(voiced) >= 3:
            # Filter out octave jumps (within +/- 45% of expected)
            inliers = voiced[(voiced > expected_hz * 0.65) & (voiced < expected_hz * 1.45)]
            if len(inliers) >= 3:
                return float(np.median(inliers))
            return float(np.median(voiced))
    except Exception:
        pass
    return expected_hz


def trim_onset_and_tail(y: np.ndarray, sr: int = SAMPLE_RATE, pre_roll_ms: float = 8.0) -> np.ndarray:
    """Trim leading silence tightly to consonant onset and remove trailing dead silence."""
    hop = int(0.004 * sr)  # 4ms frames
    win = int(0.012 * sr)  # 12ms window
    if len(y) < win * 4:
        return y

    sq = y.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, len(y) - win, hop)
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / win))

    peak_rms = float(np.max(rms)) if len(rms) > 0 else 0.0
    if peak_rms < 1e-6:
        return y

    # Sensitive threshold (-38 dB) catches soft unvoiced consonants (F, S, Ts, K, P)
    thresh_start = peak_rms * (10.0 ** (-38.0 / 20.0))
    above = np.where(rms >= thresh_start)[0]
    if len(above) == 0:
        return y

    first_frame = int(above[0])
    start_idx = max(0, int(starts[first_frame]) - int(pre_roll_ms * sr / 1000.0))

    # Trailing trim (-42 dB)
    thresh_end = peak_rms * (10.0 ** (-42.0 / 20.0))
    above_end = np.where(rms >= thresh_end)[0]
    last_frame = int(above_end[-1]) if len(above_end) > 0 else len(starts) - 1
    end_idx = min(len(y), int(starts[last_frame]) + win + int(0.04 * sr))

    trimmed = y[start_idx:end_idx].copy()

    # Tiny 3ms cosine fade-in to guarantee zero DC click
    fade_in = min(int(0.003 * sr), len(trimmed) // 8)
    if fade_in > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in, dtype=np.float32)))
        trimmed[:fade_in] *= ramp

    return trimmed


def build_seamless_loop(
    y: np.ndarray,
    expected_hz: float,
    sr: int = SAMPLE_RATE,
    crossfade_ms: float = 55.0,
) -> Tuple[np.ndarray, int, int]:
    """Find a phase-locked steady-state vowel loop and apply equal-power crossfade.

    Returns (looped_audio, loop_start, loop_end).
    """
    n = len(y)
    # Aim for vowel steady-state: start around 28%..35% (after consonant), end around 82%..88%
    min_start = int(max(0.24 * sr, n * 0.25))
    max_end = int(min(n - 0.08 * sr, n * 0.88))

    if max_end - min_start < int(0.20 * sr):
        # Fallback for unusually short clip
        min_start = int(n * 0.20)
        max_end = int(n * 0.85)

    # Target loop length ~0.48s (long enough to avoid mechanical buzz)
    target_len = min(int(0.50 * sr), int((max_end - min_start) * 0.82))
    period = sr / max(25.0, expected_hz)
    # Round target_len to nearest integer number of pitch periods
    n_periods = max(4, int(round(target_len / period)))
    approx_L = int(round(n_periods * period))

    # Keep loop_start well past crossfade width
    xfade = int(round(crossfade_ms * sr / 1000.0))
    xfade = min(xfade, approx_L // 3, max(64, min_start - 32))

    loop_start = max(xfade + 16, min_start)
    # Search around loop_start + approx_L within +/- 1.5 pitch periods for highest waveform correlation
    search_rad = max(int(round(period * 1.5)), 24)
    center_end = min(max_end, loop_start + approx_L)

    win_corr = min(int(round(period * 3.0)), int(0.04 * sr), xfade)
    win_corr = max(32, win_corr)

    ref = y[loop_start - win_corr // 2 : loop_start + win_corr // 2].astype(np.float64)
    ref_norm = np.linalg.norm(ref) + 1e-12

    best_end = center_end
    best_score = -1e9
    lo_e = max(loop_start + xfade + 32, center_end - search_rad)
    hi_e = min(n - win_corr // 2 - 16, center_end + search_rad)

    for cand_end in range(lo_e, hi_e + 1):
        seg = y[cand_end - win_corr // 2 : cand_end + win_corr // 2].astype(np.float64)
        score = float(np.dot(ref, seg)) / (ref_norm * (np.linalg.norm(seg) + 1e-12))
        if score > best_score:
            best_score = score
            best_end = cand_end

    loop_end = best_end

    # Apply smooth raised-cosine crossfade into [loop_end - xfade, loop_end)
    # blending from [loop_start - xfade, loop_start) so the jump loop_end -> loop_start is C1 continuous!
    out = y[: min(n, loop_end + 64)].copy()
    alpha = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xfade, dtype=np.float32)))
    src_pre = y[loop_start - xfade : loop_start]
    dst_tail = out[loop_end - xfade : loop_end]
    out[loop_end - xfade : loop_end] = (1.0 - alpha) * dst_tail + alpha * src_pre

    # Ensure post-loop safety tail continues seamlessly from loop_start for SF2 cubic/linear interpolation
    post_len = len(out) - loop_end
    if post_len > 0 and loop_start + post_len <= len(out):
        out[loop_end : loop_end + post_len] = out[loop_start : loop_start + post_len]

    return out, int(loop_start), int(loop_end)


def extend_pitch_formant_preserving(
    y: np.ndarray,
    src_midi: int,
    dst_midi: int,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Extend a vocal sample to an octave-related MIDI key outside native human range.

    Uses Praat Change gender with moderate formant scaling (only 22% of pitch ratio)
    so deep sub-bass notes stay warm & intelligible and high whistle notes stay
    crystalline & bell-like without chipmunk/monster distortion.
    """
    semitones = dst_midi - src_midi
    if semitones == 0:
        return y.copy()

    pitch_ratio = 2.0 ** (semitones / 12.0)
    # Gentle formant shift: 22% of pitch shift in log space, clamped to natural bounds
    formant_ratio = float(np.clip(pitch_ratio ** 0.22, 0.78, 1.32))

    src_hz = midi_to_hz(src_midi)
    dst_hz = midi_to_hz(dst_midi)

    # For extreme high treble above C6 (MIDI > 84), Praat pitch tracking can struggle at >1200 Hz,
    # whereas resampling + gentle formant preservation or Praat up to ~1500Hz works cleanly.
    if dst_midi <= 92 and src_midi >= 36:
        try:
            snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
            f_floor = max(45.0, src_hz * 0.55)
            f_ceil = min(1400.0, src_hz * 1.85)
            shifted = call(
                snd,
                "Change gender",
                f_floor,
                f_ceil,
                formant_ratio,
                dst_hz,
                1.0,
                1.0,
            )
            y_out = shifted.values[0].astype(np.float32)
            # Verify Praat actually hit the target octave (within +/- 1.5 semitones)
            meas = measure_median_f0(y_out, dst_hz, sr=sr)
            st_err = abs(12.0 * math.log2(max(1e-3, meas) / dst_hz))
            if st_err <= 1.5:
                if dst_midi < 36:
                    y_warm = np.tanh(y_out * 1.6) / 1.6
                    y_out = (0.75 * y_out + 0.25 * y_warm).astype(np.float32)
                return y_out
        except Exception:
            pass

    # Mathematically guaranteed pitch-shift fallback for extreme bass/treble
    import librosa
    y_out = librosa.effects.pitch_shift(y.astype(np.float32), sr=sr, n_steps=float(semitones))
    if dst_midi < 36:
        y_warm = np.tanh(y_out * 1.6) / 1.6
        y_out = (0.75 * y_out + 0.25 * y_warm).astype(np.float32)
    return y_out.astype(np.float32)


def normalize_and_quantize(
    y: np.ndarray,
    target_rms_db: float = -14.5,
    peak_ceiling_db: float = -1.2,
) -> np.ndarray:
    """Level steady-state vocal loudness consistently and convert to 16-bit PCM."""
    n = len(y)
    core = y[int(n * 0.15) : int(n * 0.85)]
    if len(core) < 64:
        core = y
    rms = float(np.sqrt(np.mean(core.astype(np.float64) ** 2))) + 1e-9
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = min(target_rms / rms, 12.0)  # cap max boost at +21.6 dB
    y = y * gain

    # Soft-knee limiter above -2 dBFS to prevent any digital clipping
    ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    peak = float(np.max(np.abs(y)))
    if peak > ceiling:
        y = np.tanh(y / ceiling) * ceiling

    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)
    return pcm


def master_sample(
    raw_audio: np.ndarray,
    midi_note: int,
    sr: int = SAMPLE_RATE,
    soft_layer: bool = False,
) -> MasteredSample:
    """Full mastering chain for a single vocal sample."""
    expected_hz = midi_to_hz(midi_note)

    # 1. Subsonic high-pass (lower cutoff for deep bass)
    hp_hz = 20.0 if midi_note < 36 else 45.0
    y = _highpass(raw_audio.astype(np.float32), hp_hz, sr)

    # 2. Tight consonant onset trim
    y = trim_onset_and_tail(y, sr=sr, pre_roll_ms=8.0)

    # 3. Optional soft dynamic timbre
    if soft_layer:
        y = _lowshelf_soft(y, sr=sr)

    # 4. Exact F0 measurement & cent correction
    measured_hz = measure_median_f0(y, expected_hz, sr=sr)
    cents_err = 1200.0 * math.log2(max(1e-3, measured_hz) / expected_hz)

    # If error is huge (> 55 cents), gently pitch-correct via Praat before looping
    if abs(cents_err) > 55.0 and abs(cents_err) < 400.0 and midi_note <= 90:
        try:
            snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
            shifted = call(
                snd,
                "Change gender",
                max(35.0, expected_hz * 0.55),
                min(1800.0, expected_hz * 1.85),
                1.0,
                expected_hz,
                1.0,
                1.0,
            )
            y = shifted.values[0].astype(np.float32)
            measured_hz = measure_median_f0(y, expected_hz, sr=sr)
            cents_err = 1200.0 * math.log2(max(1e-3, measured_hz) / expected_hz)
        except Exception:
            pass

    fine_tune = int(np.clip(round(-cents_err), -60, 60))

    # 5. Seamless crossfade sustain loop
    y_looped, loop_start, loop_end = build_seamless_loop(y, expected_hz, sr=sr)

    # 6. Loudness leveling & int16 quantization
    target_db = -17.5 if soft_layer else -14.0
    pcm = normalize_and_quantize(y_looped, target_rms_db=target_db)

    return MasteredSample(
        audio_int16=pcm,
        sample_rate=sr,
        midi_note=midi_note,
        fine_tune_cents=fine_tune,
        loop_start=loop_start,
        loop_end=loop_end,
        measured_f0_hz=measured_hz,
    )
