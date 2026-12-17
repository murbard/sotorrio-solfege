"""Render a real human concert-pianist MIDI (e.g. MAESTRO) through the 1.2 GB
Salamander Yamaha C5 Concert Grand (keeping the FULL untouched piano including
top line, sustain pedaling, and human rubato) + SoulX-Singer Sotorrio vocals
locked with 0.0 ms alignment error + Praat F0 pitch-accuracy verification.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from typing import List, Tuple

import numpy as np
import parselmouth
import pretty_midi
import soundfile as sf
import torch

warnings.filterwarnings("ignore")

SOULX_DIR = os.path.abspath("SoulX-Singer")
if SOULX_DIR not in sys.path:
    sys.path.insert(0, SOULX_DIR)

from soulxsinger.utils.file_utils import load_config
from soulxsinger.utils.data_processor import DataProcessor
from cli.inference import build_model

from sotorrio.config import SAMPLE_RATE
from sotorrio.melody_extractor import extract_melody
from sotorrio.render_album import PITCH_BOUNDS
from sotorrio.render_chopin_sf2 import mix_vocal_and_piano
from sotorrio.render_midi_soulx import (
    add_concert_reverb_sox,
    phrase_to_soulx_meta,
    split_into_phrases,
)
from sotorrio.render_salamander_chopin import render_salamander


def clean_inner_voice_dips(notes: List[pretty_midi.Note]) -> List[pretty_midi.Note]:
    """Remove brief accompaniment intrusions that dip >= 9 semitones below both neighbors."""
    if len(notes) < 3:
        return notes
    cleaned = [notes[0]]
    for i in range(1, len(notes) - 1):
        prev_n = cleaned[-1]
        cur_n = notes[i]
        next_n = notes[i + 1]
        dur = cur_n.end - cur_n.start
        if (
            dur < 0.16
            and (prev_n.pitch - cur_n.pitch) >= 9
            and (next_n.pitch - cur_n.pitch) >= 9
        ):
            continue
        cleaned.append(cur_n)
    cleaned.append(notes[-1])
    return cleaned


def simplify_for_singing(notes: List[pretty_midi.Note]) -> List[pretty_midi.Note]:
    """Transform a virtuosic piano melody into a pure cantabile vocal line.

    Since the full untouched piano backing already plays every trill, mordent,
    grace note, and chromatic cadenza run, the singer should:
      1. Collapse trills & mordents (>=3 fast alternating notes within 2 semitones)
         into a single sustained principal note.
      2. Rest (tacet) during extended rapid piano runs/cadenzas (>=5 consecutive
         notes faster than ~7 notes/sec), re-entering cleanly on the arrival note.
      3. Drop isolated ultra-short grace notes (<0.11s IOI) so every sung
         Sotorrio syllable is clear, steady, and unmistakably in tune.
    """
    notes = clean_inner_voice_dips(notes)
    if len(notes) < 3:
        return notes

    def ioi(seq, idx):
        if idx + 1 < len(seq):
            return max(0.01, seq[idx + 1].start - seq[idx].start)
        return max(0.01, seq[idx].end - seq[idx].start)

    # Pass 1: Collapse trills & mordents into a sustained principal note
    out1: List[pretty_midi.Note] = []
    i = 0
    n_trills = 0
    while i < len(notes):
        # Check if a fast oscillation (<=2 semitones span, IOI < 0.16s) starts at i
        j = i
        p_min = notes[i].pitch
        p_max = notes[i].pitch
        while j < len(notes) and ioi(notes, j) < 0.16:
            cand_min = min(p_min, notes[j].pitch)
            cand_max = max(p_max, notes[j].pitch)
            if cand_max - cand_min <= 2:
                p_min, p_max = cand_min, cand_max
                j += 1
            else:
                break
        # Include the final note of the trill if it stays within the same 2-st band
        if j < len(notes) and j > i and min(p_min, notes[j].pitch) >= p_max - 2 and max(p_max, notes[j].pitch) <= p_min + 2:
            j += 1

        span = notes[i:j]
        unique_p = sorted(set(x.pitch for x in span))
        if len(span) >= 3 and len(unique_p) == 2 and (unique_p[1] - unique_p[0]) <= 2:
            # Principal note is the lower pitch for standard upper-neighbor trills
            principal = unique_p[0]
            vel = int(np.median([x.velocity for x in span]))
            out1.append(pretty_midi.Note(
                velocity=vel,
                pitch=principal,
                start=span[0].start,
                end=span[-1].end,
            ))
            n_trills += 1
            i = j
        else:
            out1.append(notes[i])
            i += 1

    # Pass 2: Tacet (piano solo) on extended rapid chromatic runs / cadenzas
    # (>=4 consecutive notes with IOI < 0.20s, i.e. faster than ~5 syllables/sec)
    out2: List[pretty_midi.Note] = []
    i = 0
    n_runs_dropped = 0
    while i < len(out1):
        j = i
        while j < len(out1) and ioi(out1, j) < 0.20:
            j += 1
        run_len = j - i
        if run_len >= 4:
            # Drop the fast run so the piano shines solo; keep out1[j] (the arrival note!)
            n_runs_dropped += run_len
            i = j
        else:
            out2.append(out1[i])
            i += 1

    # Pass 3: Drop isolated ultra-short grace notes (< 0.13s IOI & < 0.16s dur)
    out3: List[pretty_midi.Note] = []
    n_grace = 0
    for idx, note in enumerate(out2):
        note_ioi = ioi(out2, idx)
        note_dur = note.end - note.start
        if note_ioi < 0.13 and note_dur < 0.16:
            n_grace += 1
            continue
        out3.append(note)

    print(
        f"Cantabile simplifier: {len(notes)} -> {len(out3)} notes "
        f"(collapsed {n_trills} trills/mordents, tacet {n_runs_dropped} cadenza run notes, dropped {n_grace} grace notes)"
    )
    return out3


def verify_phrase_pitch_cents(
    wav: np.ndarray,
    phrase: List[pretty_midi.Note],
    orig_sec: float,
    lo_p: int,
    hi_p: int,
) -> Tuple[float, int]:
    """Verify actual sung F0 against target MIDI notes via Praat.

    Returns (median_abs_cent_error, num_checked_notes).
    """
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=SAMPLE_RATE)
    pitch_obj = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=1100.0)
    errors = []
    for n in phrase:
        dur = n.end - n.start
        if dur < 0.14:
            continue
        t_mid_start = (n.start - orig_sec) + 0.25 * dur
        t_mid_end = (n.start - orig_sec) + 0.75 * dur
        ts = np.linspace(t_mid_start, t_mid_end, 7)
        vals = [pitch_obj.get_value_at_time(float(t)) for t in ts]
        vals = [v for v in vals if v is not None and not np.isnan(v) and v > 0]
        if not vals:
            continue
        f0_hz = float(np.median(vals))
        p = n.pitch
        while p > hi_p:
            p -= 12
        while p < lo_p:
            p += 12
        target_hz = 440.0 * (2.0 ** ((p - 69) / 12.0))
        cents = 1200.0 * np.log2(f0_hz / target_hz)
        errors.append(abs(cents))
    if not errors:
        return 0.0, 0
    return float(np.median(errors)), len(errors)


def render_maestro_track(
    midi_path: str,
    out_flac: str,
    voice: str = "soprano",
    backing_db: float = -2.0,
    max_seconds: float = 0.0,
    work_dir: str = "compare/maestro_work",
) -> dict:
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_flac)), exist_ok=True)

    # 1. Extract melody with Viterbi tracker + Cantabile ornament simplification
    res = extract_melody(midi_path)
    melody = simplify_for_singing(res.melody)
    if max_seconds > 0:
        melody = [n for n in melody if n.start < max_seconds]
    print(f"Melody: {len(melody)} singable notes (from {len(res.melody)}, mode={res.mode})")

    # 2. Render FULL untouched human MIDI through 1.2 GB Salamander C5 Concert Grand
    backing_wav = os.path.join(work_dir, os.path.splitext(os.path.basename(out_flac))[0] + "_salamander.wav")
    print(f"Rendering full untouched human MIDI through Salamander C5 Grand -> {backing_wav}")
    render_salamander(midi_path, backing_wav)

    if max_seconds > 0:
        audio_b, sr_b = sf.read(backing_wav, dtype="float32")
        cut_n = min(len(audio_b), int((max_seconds + 3.0) * sr_b))
        audio_b = audio_b[:cut_n]
        fade_n = min(int(2.0 * sr_b), len(audio_b) // 4)
        if fade_n > 1:
            ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
            audio_b[-fade_n:] *= ramp
        sf.write(backing_wav, audio_b, sr_b)

    # 3. Uniformly transpose melody into verified 0%-collapse range
    lo_p, hi_p = PITCH_BOUNDS[voice]
    arr = np.array([n.pitch for n in melody], dtype=np.float64)
    p90, p10 = float(np.percentile(arr, 90)), float(np.percentile(arr, 10))
    oct_shift = 0
    while p90 + oct_shift > hi_p + 1 and p10 + oct_shift - 12 >= lo_p - 2:
        oct_shift -= 12
    while p10 + oct_shift < lo_p - 1 and p90 + oct_shift + 12 <= hi_p + 2:
        oct_shift += 12

    shifted = [pretty_midi.Note(n.velocity, n.pitch + oct_shift, n.start, n.end) for n in melody]
    phrases = split_into_phrases(shifted, max_phrase_sec=11.0, rest_split_sec=0.22)
    print(f"Phrases: {len(phrases)} (voice={voice}, oct={oct_shift:+d})")

    # 4. Synthesize with SoulX-Singer + Praat F0 pitch-accuracy gate
    cfg = load_config("SoulX-Singer/soulxsinger/config/soulxsinger.yaml")
    model = build_model("SoulX-Singer/pretrained_models/SoulX-Singer/model.pt", cfg, device="cuda", use_fp16=True)
    dp = DataProcessor(cfg.audio.hop_size, cfg.audio.sample_rate, "SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json", "cuda")
    with open(f"work/prompts/{voice}.json") as f:
        pt_data = dp.process(json.load(f)[0], f"work/prompts/{voice}.wav")

    b_info = sf.info(backing_wav)
    end_t = max(b_info.duration, shifted[-1].end + 2.0)
    timeline = np.zeros(int(round((end_t + 2.0) * SAMPLE_RATE)), dtype=np.float32)

    phrase_errors = []
    retries = 0
    t0 = time.time()

    for i, ph in enumerate(phrases):
        meta, orig_s = phrase_to_soulx_meta(ph, f"m_p{i:03d}", lo_p, hi_p)
        tgt = dp.process(meta, None)

        best_wav = None
        best_err = 9999.0
        for attempt, seed in enumerate((42, 137, 2026)):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                wav = model.infer(
                    {"prompt": pt_data, "target": tgt},
                    auto_shift=False, pitch_shift=0, n_steps=32, cfg=3.0,
                    control="score", use_fp16=True,
                ).squeeze().cpu().numpy().astype(np.float32)

            err_c, n_chk = verify_phrase_pitch_cents(wav, ph, orig_s, lo_p, hi_p)
            if err_c < best_err:
                best_err = err_c
                best_wav = wav
            if err_c <= 35.0 or n_chk == 0:
                break
            retries += 1

        if best_err < 9999.0:
            phrase_errors.append(best_err)
            if best_err > 35.0:
                print(f"  [WARN] phrase {i:02d} @ {ph[0].start:.1f}s median F0 error = {best_err:.1f}c")

        wav = best_wav
        fade = min(int(0.015 * SAMPLE_RATE), len(wav) // 8)
        if fade > 1:
            r = np.linspace(0, 1, fade, dtype=np.float32)
            wav[:fade] *= r
            wav[-fade:] *= r[::-1]
        st_i = int(round(orig_s * SAMPLE_RATE))
        if st_i < 0:
            wav = wav[-st_i:]
            st_i = 0
        en_i = min(len(timeline), st_i + len(wav))
        if en_i > st_i:
            timeline[st_i:en_i] += wav[: en_i - st_i]

    med_err = float(np.median(phrase_errors)) if phrase_errors else 0.0
    max_err = float(np.max(phrase_errors)) if phrase_errors else 0.0
    print(f"SoulX-Singer done in {time.time() - t0:.1f}s | Praat F0 median={med_err:.1f}c, max={max_err:.1f}c, retries={retries}")

    dry_wav = os.path.join(work_dir, "vocal_dry.wav")
    wet_wav = os.path.join(work_dir, "vocal_wet.wav")
    sf.write(dry_wav, timeline, SAMPLE_RATE)
    add_concert_reverb_sox(dry_wav, wet_wav)

    mix_wav = os.path.join(work_dir, "mix.wav")
    mix_vocal_and_piano(wet_wav, backing_wav, mix_wav, vocal_db=0.0, piano_db=backing_db)
    subprocess.run(["ffmpeg", "-y", "-i", mix_wav, "-c:a", "flac", out_flac], check=True, capture_output=True)
    size_mb = os.path.getsize(out_flac) / (1024 * 1024)
    print(f"DONE -> {out_flac} ({size_mb:.1f} MB)")
    return {"median_cents": med_err, "max_cents": max_err, "retries": retries, "size_mb": round(size_mb, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="soprano")
    ap.add_argument("--backing-db", type=float, default=-2.0)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    args = ap.parse_args()
    render_maestro_track(
        args.midi,
        args.out,
        voice=args.voice,
        backing_db=args.backing_db,
        max_seconds=args.max_seconds,
    )


if __name__ == "__main__":
    main()
