"""Direct MIDI -> Sotorrio SoulX-Singer neural vocal renderer.

Takes any MIDI file, extracts the monophonic melodic line, maps every MIDI note
to its Sotorrio 12-tone solfege syllable, splits into natural musical breath
phrases, renders flowing bel-canto vocals directly with SoulX-Singer, applies
gentle concert-hall warmth, and optionally mixes with a FluidSynth piano backing.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import List, Tuple

import numpy as np
import pretty_midi
import soundfile as sf
import torch

SOULX_DIR = os.path.abspath("SoulX-Singer")
if SOULX_DIR not in sys.path:
    sys.path.insert(0, SOULX_DIR)

from soulxsinger.utils.file_utils import load_config
from soulxsinger.utils.data_processor import DataProcessor
from cli.inference import build_model

from sotorrio.config import SAMPLE_RATE, SYLLABLE_BY_PC
from sotorrio.render_chopin_sf2 import (
    SF2_PIANO,
    mix_vocal_and_piano,
    render_fluidsynth,
    save_single_track_midi,
    split_melody_and_backing,
)


def split_into_phrases(
    notes: List[pretty_midi.Note],
    max_phrase_sec: float = 11.5,
    rest_split_sec: float = 0.25,
) -> List[List[pretty_midi.Note]]:
    """Split a monophonic note list into natural vocal phrases of ~4-12 seconds."""
    if not notes:
        return []

    phrases: List[List[pretty_midi.Note]] = []
    cur: List[pretty_midi.Note] = [notes[0]]

    for n in notes[1:]:
        prev = cur[-1]
        gap = n.start - prev.end
        cur_dur = n.end - cur[0].start

        if gap >= rest_split_sec or (cur_dur > max_phrase_sec and len(cur) >= 3):
            phrases.append(cur)
            cur = [n]
        else:
            cur.append(n)

    if cur:
        phrases.append(cur)
    return phrases


def phrase_to_soulx_meta(
    phrase: List[pretty_midi.Note],
    phrase_id: str,
    min_pitch: int = 53,
    max_pitch: int = 84,
    lead_pad: float = 0.18,
    tail_pad: float = 0.28,
) -> Tuple[dict, float]:
    """Convert a musical phrase of MIDI notes into SoulX-Singer score metadata.

    Notes outside [min_pitch, max_pitch] are octave-wrapped (preserving the exact
    Sotorrio syllable and harmonic class while staying inside natural human range).
    Returns (meta_dict, phrase_origin_sec) where phrase_origin_sec is the MIDI time
    corresponding to sample 0 of the generated phrase audio.
    """
    t0 = phrase[0].start
    origin_sec = t0 - lead_pad

    durs: List[str] = [f"{lead_pad:.3f}"]
    phs: List[str] = ["<SP>"]
    pitches: List[str] = ["0"]
    types: List[str] = ["1"]
    texts: List[str] = ["<SP>"]

    # Choose ONE uniform octave shift (-12, 0, +12) for the ENTIRE phrase first,
    # so phrases written an octave higher (e.g. Verse 2 in Standchen / La Donna)
    # shift cleanly together without jarring mid-phrase octave switches!
    ph_pitches = [n.pitch for n in phrase]
    best_ph_oct = 0
    best_ph_out = 10**9
    for cand_oct in (0, -12, 12, -24, 24):
        out_cnt = sum(1 for x in ph_pitches if (x + cand_oct < min_pitch or x + cand_oct > max_pitch))
        if (out_cnt, abs(cand_oct)) < (best_ph_out, abs(best_ph_oct)):
            best_ph_out = out_cnt
            best_ph_oct = cand_oct

    cursor = t0
    for idx, n in enumerate(phrase):
        # Connect intra-phrase gaps (< 0.45s) into continuous syrupy bel canto legato
        gap = n.start - cursor
        if gap >= 0.45:
            durs.append(f"{gap:.3f}")
            phs.append("<SP>")
            pitches.append("0")
            types.append("1")
            texts.append("<SP>")
            cursor = n.start

        # Extend note cleanly to meet next note for seamless syrupy legato
        end_t = n.end
        if idx + 1 < len(phrase) and (phrase[idx + 1].start - end_t) < 0.45:
            end_t = max(end_t, phrase[idx + 1].start)
        dur = max(0.08, end_t - cursor)

        # Apply uniform phrase octave shift first; only wrap extreme single outliers
        p = n.pitch + best_ph_oct
        while p > max_pitch:
            p -= 12
        while p < min_pitch:
            p += 12

        syl = SYLLABLE_BY_PC[p % 12]
        durs.append(f"{dur:.3f}")
        phs.append(syl.phoneme)
        pitches.append(str(p))
        types.append("2")
        texts.append(syl.name)
        cursor += dur

    durs.append(f"{tail_pad:.3f}")
    phs.append("<SP>")
    pitches.append("0")
    types.append("1")
    texts.append("<SP>")

    total_sec = sum(float(x) for x in durs)
    total_ms = int(round(total_sec * 1000))
    n_frames = int(round(total_sec * SAMPLE_RATE / 480))

    meta = {
        "index": phrase_id,
        "language": "English",
        "time": [0, total_ms],
        "duration": " ".join(durs),
        "text": " ".join(texts),
        "phoneme": " ".join(phs),
        "note_pitch": " ".join(pitches),
        "note_type": " ".join(types),
        "f0": " ".join(["0.0"] * n_frames),
    }
    return meta, origin_sec


def add_concert_reverb_sox(in_wav: str, out_wav: str) -> None:
    """Apply subtle, tasteful concert-hall vocal reverb and convert to 44.1kHz stereo."""
    cmd = [
        "sox",
        in_wav,
        "-r", "44100",
        "-c", "2",
        out_wav,
        "reverb", "32", "50", "65", "100", "15", "0",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"sox reverb failed: {res.stderr}")


def render_midi_with_soulx(
    midi_path: str,
    out_dir: str,
    voice: str = "soprano",
    melody_track: int = 0,
    max_seconds: float = 0.0,
    with_piano: bool = True,
    seed: int = 42,
) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    melody, backing, end_t = split_melody_and_backing(midi_path, melody_track=melody_track)

    if max_seconds > 0:
        melody = [n for n in melody if n.start < max_seconds]
        backing = [n for n in backing if n.start < max_seconds]
        end_t = min(end_t, max_seconds + 2.0)

    phrases = split_into_phrases(melody, max_phrase_sec=11.0, rest_split_sec=0.22)
    print(f"Direct SoulX-Singer render: {len(melody)} notes in {len(phrases)} phrases ({end_t:.1f}s) using '{voice}'")

    cfg = load_config("SoulX-Singer/soulxsinger/config/soulxsinger.yaml")
    model = build_model(
        "SoulX-Singer/pretrained_models/SoulX-Singer/model.pt",
        cfg,
        device="cuda",
        use_fp16=True,
    )
    dp = DataProcessor(
        hop_size=cfg.audio.hop_size,
        sample_rate=cfg.audio.sample_rate,
        phoneset_path="SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json",
        device="cuda",
    )

    prompt_wav = os.path.join("work/prompts", f"{voice}.wav")
    prompt_json = os.path.join("work/prompts", f"{voice}.json")
    with open(prompt_json, "r", encoding="utf-8") as f:
        pt_meta = json.load(f)[0]
    pt_data = dp.process(pt_meta, prompt_wav)

    # Voice-appropriate verified 0%-collapse SoulX-Singer pitch bounds
    pitch_bounds = {
        "soprano": (58, 76),  # A#3 - E5 (100% pitch-accurate in SoulX-Singer)
        "alto":    (53, 75),  # F3  - D#5
        "tenor":   (48, 70),  # C3  - A#4
        "bass":    (40, 62),  # E2  - D4
    }
    lo_p, hi_p = pitch_bounds.get(voice, (58, 76))

    # Uniform octave transposition for the ENTIRE melody so intervals & phrasing
    # are never broken by mid-phrase octave jumps, while staying inside SoulX-Singer's
    # 100% pitch-accurate range!
    pitches_arr = np.array([n.pitch for n in melody], dtype=np.float64)
    p90 = float(np.percentile(pitches_arr, 90))
    p10 = float(np.percentile(pitches_arr, 10))
    oct_shift = 0
    while p90 + oct_shift > hi_p + 1 and p10 + oct_shift - 12 >= lo_p - 2:
        oct_shift -= 12
    while p10 + oct_shift < lo_p - 1 and p90 + oct_shift + 12 <= hi_p + 2:
        oct_shift += 12

    if oct_shift != 0:
        print(f"Applying uniform {oct_shift:+d} semitone octave shift to keep melody in natural {voice} tessitura (MIDI {lo_p}..{hi_p})")
        shifted_melody = [
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch + oct_shift, start=n.start, end=n.end)
            for n in melody
        ]
        phrases = split_into_phrases(shifted_melody, max_phrase_sec=11.0, rest_split_sec=0.22)

    total_samples = int(round((end_t + 3.0) * SAMPLE_RATE))
    timeline = np.zeros(total_samples, dtype=np.float32)

    t_start = time.time()
    for p_idx, phrase in enumerate(phrases):
        meta, origin_sec = phrase_to_soulx_meta(
            phrase,
            phrase_id=f"phrase_{p_idx:03d}",
            min_pitch=lo_p,
            max_pitch=hi_p,
        )
        tgt_data = dp.process(meta, None)

        # Keep consistent seed across phrases for stable singer timbre
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        with torch.no_grad():
            audio = model.infer(
                {"prompt": pt_data, "target": tgt_data},
                auto_shift=False,
                pitch_shift=0,
                n_steps=32,
                cfg=3.0,
                control="score",
                use_fp16=True,
            )
        wav = audio.squeeze().cpu().numpy().astype(np.float32)

        # Gentle 15ms fade-in/out on phrase edges to prevent boundary clicks
        fade = min(int(0.015 * SAMPLE_RATE), len(wav) // 8)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[:fade] *= ramp
            wav[-fade:] *= ramp[::-1]

        start_idx = int(round(origin_sec * SAMPLE_RATE))
        if start_idx < 0:
            wav = wav[-start_idx:]
            start_idx = 0
        end_idx = min(total_samples, start_idx + len(wav))
        if end_idx > start_idx:
            timeline[start_idx:end_idx] += wav[: end_idx - start_idx]

        print(f"  Phrase {p_idx + 1:2d}/{len(phrases)}: {len(phrase):2d} notes, t={phrase[0].start:6.2f}..{phrase[-1].end:6.2f}s")

    print(f"SoulX-Singer synthesis finished in {time.time() - t_start:.1f}s")

    dry_wav = os.path.join(out_dir, f"vocal_soulx_{voice}_dry.wav")
    wet_wav = os.path.join(out_dir, f"vocal_soulx_{voice}_wet.wav")
    sf.write(dry_wav, timeline, SAMPLE_RATE)
    add_concert_reverb_sox(dry_wav, wet_wav)

    mix_wav = ""
    if with_piano:
        bak_mid = os.path.join(out_dir, "backing.mid")
        bak_wav = os.path.join(out_dir, "piano_backing.wav")
        if not os.path.isfile(bak_wav):
            save_single_track_midi(backing, bak_mid, program=0, vel_scale=0.82)
            render_fluidsynth(SF2_PIANO, bak_mid, bak_wav, gain=0.7)
        mix_wav = os.path.join(out_dir, f"chopin_op9_no2_soulx_{voice}.wav")
        mix_vocal_and_piano(wet_wav, bak_wav, mix_wav, vocal_db=0.5, piano_db=-7.0)

    return wet_wav, mix_wav


def main():
    ap = argparse.ArgumentParser(description="Direct MIDI -> Sotorrio SoulX-Singer renderer")
    ap.add_argument("--midi", default="demos/chopin_op9_no2.mid")
    ap.add_argument("--out-dir", default="demos/chopin")
    ap.add_argument("--voice", default="soprano", choices=["soprano", "alto", "tenor", "bass"])
    ap.add_argument("--track", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="0 = full piece")
    ap.add_argument("--no-piano", action="store_true")
    args = ap.parse_args()

    render_midi_with_soulx(
        midi_path=args.midi,
        out_dir=args.out_dir,
        voice=args.voice,
        melody_track=args.track,
        max_seconds=args.max_seconds,
        with_piano=not args.no_piano,
    )


if __name__ == "__main__":
    main()
