"""Batch-render a 10-track classical Sotorrio solfege album using SoulX-Singer
paired with varied, tailored backing instruments (Salamander Concert Grand Piano,
Classical Nylon Guitar, Concert Harp, Harpsichord, and Warm String Ensemble).
"""

import json
import os
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from typing import List

import numpy as np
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
from sotorrio.render_chopin_sf2 import (
    SF2_PIANO as FLUID_GM_SF2,
    mix_vocal_and_piano,
    split_melody_and_backing,
)
from sotorrio.render_midi_soulx import (
    add_concert_reverb_sox,
    phrase_to_soulx_meta,
    split_into_phrases,
)
from sotorrio.render_salamander_chopin import (
    build_pedaled_backing_midi,
    render_salamander,
)


@dataclass(frozen=True)
class AlbumTrack:
    slug: str
    title: str
    voice: str           # soprano | alto | tenor | bass
    backing_kind: str    # salamander_piano | nylon_guitar | jazz_guitar | concert_harp | harpsichord | strings
    melody_track: int = 0
    backing_db: float = -6.0
    max_seconds: float = 0.0  # 0 = full piece
    tempo_scale: float = 1.0  # < 1.0 slows down (e.g. 0.75 = 75% speed)


ALBUM: List[AlbumTrack] = [
    AlbumTrack("01_satie_gymnopedie1",     "Satie - Gymnopedie No. 1",            "alto",    "concert_harp",     0, -5.5),
    AlbumTrack("02_beethoven_fur_elise",   "Beethoven - Fur Elise",               "soprano", "nylon_guitar",     0, -6.0),
    AlbumTrack("03_beethoven_moonlight1",  "Beethoven - Moonlight Sonata Mvt 1",  "tenor",   "salamander_piano", 0, -5.5),
    AlbumTrack("04_debussy_clair_de_lune", "Debussy - Clair de Lune",             "soprano", "salamander_piano", 0, -5.5),
    AlbumTrack("05_bach_air_g_string",     "Bach - Air on the G String",          "soprano", "nylon_guitar",     0, -5.5),
    AlbumTrack("06_mozart_alla_turca",     "Mozart - Rondo Alla Turca",           "soprano", "harpsichord",      0, -6.5),
    AlbumTrack("07_schubert_ave_maria",    "Schubert - Ave Maria",                "alto",    "concert_harp",     0, -6.0, max_seconds=155.0),
    AlbumTrack("08_schumann_traumerei",    "Schumann - Traumerei",                "tenor",   "salamander_piano", 0, -5.5),
    AlbumTrack("09_joplin_maple_leaf_rag", "Joplin - Maple Leaf Rag (slowed)",    "tenor",   "salamander_piano", 0, -6.0, max_seconds=145.0, tempo_scale=0.75),
    AlbumTrack("10_jazz_fly_me_to_the_moon","Jazz - Fly Me to the Moon",          "alto",    "jazz_guitar",      0, -5.5),
]

PITCH_BOUNDS = {
    "soprano": (58, 76),
    "alto":    (53, 75),
    "tenor":   (48, 70),
    "bass":    (40, 62),
}

DEDICATED_SF2 = {
    "nylon_guitar": (
        "work/sf2_instruments/SpanishClassicalGuitar-SF2-20190618/SpanishClassicalGuitar-20190618.sf2",
        0, 0.72, 0.55,
    ),
    "jazz_guitar": (
        "work/sf2_instruments/EGuitarFSBS-jazz SF2-20260807/EGuitarFSBS-jazz bridge 20260807.sf2",
        0, 0.72, 0.50,
    ),
    "concert_harp": (
        "work/sf2_instruments/ConcertHarp-SF2-20200702/ConcertHarp-20200702.sf2",
        0, 0.75, 0.75,
    ),
    "harpsichord": (FLUID_GM_SF2, 6,  0.60, 0.45),
    "strings":     (FLUID_GM_SF2, 48, 0.55, 0.78),
}


def render_backing(
    backing_notes: List[pretty_midi.Note],
    kind: str,
    work_dir: str,
) -> str:
    mid_path = os.path.join(work_dir, f"backing_{kind}.mid")
    wav_path = os.path.join(work_dir, f"backing_{kind}.wav")

    if kind == "salamander_piano":
        build_pedaled_backing_midi(backing_notes, mid_path)
        render_salamander(mid_path, wav_path)
        return wav_path

    sf2_path, prog, vel_scale, room = DEDICATED_SF2[kind]
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=prog)

    notes = sorted(backing_notes, key=lambda n: (n.start, n.pitch))
    for n in notes:
        vel = int(np.clip(round(n.velocity * vel_scale), 32, 92))
        end = n.end
        if kind == "strings":
            # Smooth legato sustain for string ensemble
            end = max(end, n.start + 0.35) + 0.08
        elif kind == "concert_harp":
            # Let harp arpeggios ring naturally
            end = max(end, n.start + 0.65)
        elif kind in ("nylon_guitar", "jazz_guitar"):
            # Let plucked guitar notes ring slightly warmer
            end = max(end, n.start + 0.35)
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=n.pitch, start=n.start, end=end))

    pm.instruments.append(inst)
    pm.write(mid_path)

    cmd = [
        "fluidsynth",
        "-ni",
        "-g", "1.1",
        "-r", "44100",
        "-o", "synth.reverb.active=1",
        "-o", f"synth.reverb.room-size={room}",
        "-o", "synth.reverb.damp=0.45",
        "-o", "synth.reverb.level=0.55",
        "-F", wav_path,
        sf2_path,
        mid_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"fluidsynth failed for {kind}: {res.stderr}")
    return wav_path


def render_track(
    track: AlbumTrack,
    model: torch.nn.Module,
    dp: DataProcessor,
    prompts_cache: dict,
    out_root: str = "album",
) -> str:
    midi_path = os.path.join(out_root, "midis", f"{track.slug}.mid")
    work_dir = os.path.join(out_root, "work", track.slug)
    final_dir = os.path.join(out_root, "tracks")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)

    out_flac = os.path.join(final_dir, f"{track.slug}_{track.voice}_{track.backing_kind}.flac")
    if os.path.isfile(out_flac):
        print(f"[SKIP] {track.slug} already exists -> {out_flac}")
        return out_flac

    melody, backing, end_t = split_melody_and_backing(midi_path, melody_track=track.melody_track)
    if track.tempo_scale != 1.0:
        inv = 1.0 / track.tempo_scale
        melody = [
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start * inv, end=n.end * inv)
            for n in melody
        ]
        backing = [
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start * inv, end=n.end * inv)
            for n in backing
        ]
        end_t *= inv
    if track.max_seconds > 0:
        melody = [n for n in melody if n.start < track.max_seconds]
        backing = [n for n in backing if n.start < track.max_seconds]
        end_t = min(end_t, track.max_seconds + 2.5)

    lo_p, hi_p = PITCH_BOUNDS[track.voice]
    pitches_arr = np.array([n.pitch for n in melody], dtype=np.float64)
    p90 = float(np.percentile(pitches_arr, 90))
    p10 = float(np.percentile(pitches_arr, 10))
    oct_shift = 0
    while p90 + oct_shift > hi_p + 1 and p10 + oct_shift - 12 >= lo_p - 2:
        oct_shift -= 12
    while p10 + oct_shift < lo_p - 1 and p90 + oct_shift + 12 <= hi_p + 2:
        oct_shift += 12

    shifted_melody = [
        pretty_midi.Note(velocity=n.velocity, pitch=n.pitch + oct_shift, start=n.start, end=n.end)
        for n in melody
    ]
    phrases = split_into_phrases(shifted_melody, max_phrase_sec=11.0, rest_split_sec=0.22)

    print(
        f"\n=== {track.title} ===\n"
        f"    voice={track.voice} (oct_shift={oct_shift:+d}), backing={track.backing_kind}, "
        f"{len(melody)} notes in {len(phrases)} phrases ({end_t:.1f}s)"
    )

    pt_data = prompts_cache[track.voice]
    total_samples = int(round((end_t + 3.5) * SAMPLE_RATE))
    timeline = np.zeros(total_samples, dtype=np.float32)

    t0 = time.time()
    for p_idx, phrase in enumerate(phrases):
        meta, origin_sec = phrase_to_soulx_meta(
            phrase,
            phrase_id=f"{track.slug}_p{p_idx:03d}",
            min_pitch=lo_p,
            max_pitch=hi_p,
        )
        tgt_data = dp.process(meta, None)

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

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

    print(f"    SoulX-Singer rendered in {time.time() - t0:.1f}s")

    dry_wav = os.path.join(work_dir, "vocal_dry.wav")
    wet_wav = os.path.join(work_dir, "vocal_wet.wav")
    sf.write(dry_wav, timeline, SAMPLE_RATE)
    add_concert_reverb_sox(dry_wav, wet_wav)

    bak_wav = render_backing(backing, track.backing_kind, work_dir)
    mix_wav = os.path.join(work_dir, "mix.wav")
    mix_vocal_and_piano(wet_wav, bak_wav, mix_wav, vocal_db=0.5, piano_db=track.backing_db)

    # Encode lossless FLAC with gentle 2s fade-out if truncated (e.g. Ave Maria verse 1)
    if track.max_seconds > 0:
        cmd = [
            "ffmpeg", "-y", "-i", mix_wav,
            "-af", f"afade=t=out:st={track.max_seconds - 1.5:.1f}:d=2.5",
            "-t", f"{track.max_seconds + 1.2:.1f}",
            "-c:a", "flac", out_flac,
        ]
    else:
        cmd = ["ffmpeg", "-y", "-i", mix_wav, "-c:a", "flac", out_flac]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"    Saved -> {out_flac} ({os.path.getsize(out_flac)/(1024*1024):.1f} MB)")
    return out_flac


def main():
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

    prompts_cache = {}
    for v in ("soprano", "alto", "tenor", "bass"):
        with open(f"work/prompts/{v}.json", "r", encoding="utf-8") as f:
            pt_meta = json.load(f)[0]
        prompts_cache[v] = dp.process(pt_meta, f"work/prompts/{v}.wav")

    t_all = time.time()
    for track in ALBUM:
        render_track(track, model, dp, prompts_cache)
    print(f"\nALL {len(ALBUM)} ALBUM TRACKS FINISHED in {(time.time() - t_all)/60:.1f} min!")


if __name__ == "__main__":
    main()
