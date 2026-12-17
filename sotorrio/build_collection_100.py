"""Resumable 100-piece Absolute Pitch Sotorrio Collection batch renderer.

Pipeline per track:
  1. Load MIDI (applying optional tempo_scale for fast ragtime pieces).
  2. Music-theory melody extraction (dedicated vocal track or Viterbi DP)
     + Cantabile Ornament Simplifier (trills/mordents held on principal note,
     rapid cadenza runs tacet for piano solo, tiny grace notes dropped).
  3. Render FULL untouched backing (keeping the top line!) at -2.0 dB through
     Salamander C5 Grand Piano, Rolled Concert Harp, or Spanish Classical
     Guitar at 44,100 Hz.
  4. Synthesize Sotorrio 12-tone solfege vocals with SoulX-Singer using
     principled duration-weighted transposition, phrase-level uniform octave
     alignment, and syrupy bel canto legato.
  5. Pre-PSOLA glitch retry (>110c) followed by natural-vibrato Praat PSOLA
     note-centering (vibrato_keep=1.0 + 25 ms legato glide) to exact A=440.0 Hz.
  6. Save 44.1 kHz stereo FLAC + append QA metrics to collection_100/qa_report.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from typing import Dict, List, Tuple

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
from sotorrio.pitch_lock import pitch_lock_phrase_psola
from sotorrio.render_album import DEDICATED_SF2, PITCH_BOUNDS
from sotorrio.render_chopin_sf2 import mix_vocal_and_piano
from sotorrio.render_maestro_salamander import simplify_for_singing
from sotorrio.render_midi_soulx import (
    add_concert_reverb_sox,
    phrase_to_soulx_meta,
    split_into_phrases,
)
from sotorrio.render_salamander_chopin import build_pedaled_backing_midi, render_salamander

CATALOG_PATH = "collection_100/catalog_100.json"
TRACKS_DIR = "collection_100/tracks"
WORK_DIR = "collection_100/work"
QA_PATH = "collection_100/qa_report.json"


def find_optimal_transposition(
    melody: List[pretty_midi.Note], lo_p: int, hi_p: int
) -> Tuple[int, int, int]:
    """Find (vocal_shift, backing_shift, n_folded) minimizing total duration (seconds)
    of out-of-range notes.

    Weighting by note duration is principled and universal: if the piece fits
    within [lo_p, hi_p], it achieves 0.0s folded (zero octave folds); if the
    piece exceeds the voice's span, it naturally prioritizes keeping long
    sustained melody/climax notes unfolded over fleeting ornamental notes.
    """
    pitches = np.array([n.pitch for n in melody], dtype=np.int32)
    durs = np.array([max(0.05, n.end - n.start) for n in melody], dtype=np.float64)

    center = 0.5 * (lo_p + hi_p)
    best_key = (1e18, 999, 999.0)
    best_res = (0, 0, 0)

    for v_shift in range(-36, 37):
        shifted = pitches + v_shift
        out_mask = (shifted < lo_p) | (shifted > hi_p)
        folded_sec = float(np.sum(durs[out_mask]))
        n_folded = int(np.sum(out_mask))
        # Equivalent mod-12 shift in [-5, +6] for the backing instrument
        b_shift = ((v_shift + 5) % 12) - 5
        dist_center = abs(float(np.median(shifted)) - center)
        key = (round(folded_sec, 4), abs(b_shift), dist_center)
        if key < best_key:
            best_key = key
            best_res = (v_shift, b_shift, n_folded)
    return best_res


def transpose_midi_file(src_midi: str, dst_midi: str, semitones: int) -> str:
    """Transpose all non-drum notes in a MIDI file by `semitones`, keeping all CCs."""
    if semitones == 0:
        return src_midi
    pm = pretty_midi.PrettyMIDI(src_midi)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            n.pitch = int(np.clip(n.pitch + semitones, 21, 108))
    pm.write(dst_midi)
    return dst_midi


def scale_midi_tempo(src_midi: str, dst_midi: str, tempo_scale: float) -> str:
    """Scale all note and CC timestamps by 1/tempo_scale (e.g., 0.75 = 75% speed)."""
    if abs(tempo_scale - 1.0) < 1e-4:
        return src_midi
    pm = pretty_midi.PrettyMIDI(src_midi)
    factor = 1.0 / tempo_scale
    out = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    for inst in pm.instruments:
        new_inst = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        for n in inst.notes:
            new_inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start * factor, n.end * factor))
        for cc in inst.control_changes:
            new_inst.control_changes.append(pretty_midi.ControlChange(cc.number, cc.value, cc.time * factor))
        out.instruments.append(new_inst)
    out.write(dst_midi)
    return dst_midi


def render_full_backing(
    midi_path: str,
    backing_kind: str,
    source_type: str,
    out_wav: str,
    work_dir: str,
    max_seconds: float = 0.0,
) -> None:
    """Render FULL backing (keeping the top melodic line intact!)."""
    if backing_kind == "salamander_piano":
        if source_type == "maestro":
            # Untouched real human concert pianist MIDI (keep real pedaling & velocities!)
            render_salamander(midi_path, out_wav)
        else:
            pm = pretty_midi.PrettyMIDI(midi_path)
            all_notes = [n for inst in pm.instruments if not inst.is_drum for n in inst.notes]
            ped_mid = os.path.join(work_dir, "full_pedaled.mid")
            build_pedaled_backing_midi(all_notes, ped_mid)
            render_salamander(ped_mid, out_wav)
    else:
        sf2_path, prog, vel_scale, room = DEDICATED_SF2[backing_kind]
        pm = pretty_midi.PrettyMIDI(midi_path)
        all_notes = sorted(
            [n for inst in pm.instruments if not inst.is_drum for n in inst.notes],
            key=lambda n: (n.start, n.pitch),
        )
        out_pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
        inst = pretty_midi.Instrument(program=prog)
        # For concert harp, gently roll simultaneous chord notes (25ms arpeggiation)
        # and let strings ring warmly (2.2s sustain) for a lush, singing harp feel
        if backing_kind == "concert_harp":
            idx_h = 0
            while idx_h < len(all_notes):
                t0 = all_notes[idx_h].start
                grp = [all_notes[idx_h]]
                j_h = idx_h + 1
                while j_h < len(all_notes) and (all_notes[j_h].start - t0) < 0.02:
                    grp.append(all_notes[j_h])
                    j_h += 1
                grp.sort(key=lambda x: x.pitch)
                for k_h, n in enumerate(grp):
                    vel = int(np.clip(round(n.velocity * vel_scale), 38, 96))
                    st = n.start + k_h * 0.024
                    en = max(n.end, st + 2.2)
                    inst.notes.append(pretty_midi.Note(velocity=vel, pitch=n.pitch, start=st, end=en))
                idx_h = j_h
        else:
            for n in all_notes:
                vel = int(np.clip(round(n.velocity * vel_scale), 36, 98))
                end = n.end
                if backing_kind in ("nylon_guitar", "jazz_guitar"):
                    end = max(end, n.start + 0.40)
                inst.notes.append(pretty_midi.Note(velocity=vel, pitch=n.pitch, start=n.start, end=end))
        out_pm.instruments.append(inst)
        mid_tmp = os.path.join(work_dir, f"full_{backing_kind}.mid")
        out_pm.write(mid_tmp)

        reverb_level = "0.52" if backing_kind == "concert_harp" else "0.42"
        reverb_room = "0.84" if backing_kind == "concert_harp" else str(room)
        cmd = [
            "fluidsynth", "-ni", "-g", "1.1", "-r", "44100",
            "-o", "synth.reverb.active=1",
            "-o", f"synth.reverb.room-size={reverb_room}",
            "-o", "synth.reverb.damp=0.40",
            "-o", f"synth.reverb.level={reverb_level}",
            "-F", out_wav, sf2_path, mid_tmp,
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    if max_seconds > 0:
        audio, sr = sf.read(out_wav, dtype="float32")
        cut_n = min(len(audio), int((max_seconds + 3.0) * sr))
        if cut_n < len(audio):
            audio = audio[:cut_n]
            fade_n = min(int(2.5 * sr), len(audio) // 4)
            if fade_n > 1:
                ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                if audio.ndim == 2:
                    audio[-fade_n:] *= ramp[:, None]
                else:
                    audio[-fade_n:] *= ramp
            sf.write(out_wav, audio, sr)


def check_phrase_f0_strict(
    wav: np.ndarray,
    phrase: List[pretty_midi.Note],
    orig_sec: float,
    lo_p: int,
    hi_p: int,
) -> Tuple[float, float, int]:
    """Strict per-note + per-phrase Praat F0 pitch-accuracy verification.

    Returns (median_abs_cents, max_abs_cents, num_checked_notes).
    """
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=SAMPLE_RATE)
    pitch_obj = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=1100.0)
    errors = []
    for n in phrase:
        dur = n.end - n.start
        if dur < 0.16:
            continue
        ts = np.linspace((n.start - orig_sec) + 0.25 * dur, (n.start - orig_sec) + 0.75 * dur, 9)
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
        cents = abs(1200.0 * np.log2(f0_hz / target_hz))
        errors.append(cents)
    if not errors:
        return 0.0, 0.0, 0
    return float(np.median(errors)), float(np.max(errors)), len(errors)


def load_qa() -> Dict[str, dict]:
    if os.path.isfile(QA_PATH):
        try:
            with open(QA_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_qa(qa: Dict[str, dict]) -> None:
    tmp = QA_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=2)
    os.replace(tmp, QA_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0, help="0-based start index")
    ap.add_argument("--end", type=int, default=100, help="0-based exclusive end index")
    ap.add_argument("--slugs", nargs="*", help="Optional specific slugs to render")
    ap.add_argument("--backing-db", type=float, default=-2.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(TRACKS_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)

    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    if args.slugs:
        slug_set = set(args.slugs)
        selected = [c for c in catalog if c["slug"] in slug_set]
    else:
        selected = catalog[args.start : args.end]

    # Filter out already-done tracks unless --force
    todo = []
    for item in selected:
        out_flac = os.path.join(TRACKS_DIR, f"{item['slug']}.flac")
        if os.path.isfile(out_flac) and not args.force:
            print(f"[SKIP] {item['slug']} already rendered")
            continue
        todo.append(item)

    if not todo:
        print("Nothing to render — all selected tracks already exist.")
        return

    print(f"Loading SoulX-Singer once on CUDA for {len(todo)} tracks...")
    cfg = load_config("SoulX-Singer/soulxsinger/config/soulxsinger.yaml")
    model = build_model("SoulX-Singer/pretrained_models/SoulX-Singer/model.pt", cfg, device="cuda", use_fp16=True)
    dp = DataProcessor(cfg.audio.hop_size, cfg.audio.sample_rate, "SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json", "cuda")

    prompts = {}
    for v in ("soprano", "alto", "tenor", "bass"):
        with open(f"work/prompts/{v}.json") as f:
            prompts[v] = dp.process(json.load(f)[0], f"work/prompts/{v}.wav")

    qa = load_qa()

    for idx, item in enumerate(todo, 1):
        slug = item["slug"]
        title = item["title"]
        voice = item["voice"]
        backing = item["backing"]
        max_sec = float(item.get("max_seconds", 0.0))
        tempo_scale = float(item.get("tempo_scale", 1.0))
        src_type = item.get("source_type", "midi")

        print(f"\n[{idx}/{len(todo)}] === {slug}: {title} ({voice} / {backing}) ===", flush=True)
        t_track = time.time()
        twork = os.path.join(WORK_DIR, slug)
        os.makedirs(twork, exist_ok=True)

        midi_in = item["midi_path"]
        if abs(tempo_scale - 1.0) > 1e-4:
            midi_in = scale_midi_tempo(midi_in, os.path.join(twork, "scaled.mid"), tempo_scale)

        res = extract_melody(midi_in)
        # Only apply Cantabile Ornament Simplifier to instrumental piano adaptations;
        # pieces originally written to be sung (dedicated_track vocal lines) keep
        # every written mordent, turn, and vocal ornament intact!
        if res.mode == "dedicated_track":
            melody = list(res.melody)
        else:
            melody = simplify_for_singing(res.melody)
        if max_sec > 0:
            melody = [n for n in melody if n.start < max_sec]
        if len(melody) < 8:
            print(f"  [WARN] Too few melody notes ({len(melody)}), skipping {slug}")
            continue

        lo_p, hi_p = PITCH_BOUNDS[voice]
        vocal_shift, backing_shift, n_folded = find_optimal_transposition(melody, lo_p, hi_p)
        print(
            f"  Transposition: vocal={vocal_shift:+d}st, backing={backing_shift:+d}st, "
            f"octave_folds={n_folded}/{len(melody)}",
            flush=True,
        )

        backing_midi = transpose_midi_file(midi_in, os.path.join(twork, "transposed.mid"), backing_shift)
        backing_wav = os.path.join(twork, "backing.wav")
        render_full_backing(backing_midi, backing, src_type, backing_wav, twork, max_seconds=max_sec)

        shifted = [pretty_midi.Note(n.velocity, n.pitch + vocal_shift, n.start, n.end) for n in melody]
        oct_shift = vocal_shift
        phrases = split_into_phrases(shifted, max_phrase_sec=18.0, rest_split_sec=0.65)

        b_info = sf.info(backing_wav)
        end_t = max(b_info.duration, shifted[-1].end + 2.0)
        timeline = np.zeros(int(round((end_t + 2.0) * SAMPLE_RATE)), dtype=np.float32)

        pt_data = prompts[voice]
        phrase_meds = []
        phrase_maxs = []
        retries = 0
        flagged_phrases = 0

        for pi, ph in enumerate(phrases):
            # Shift the ENTIRE phrase uniformly by -12/0/+12 if needed so Verse 2
            # octave-up sections never suffer jarring mid-phrase note-by-note folds!
            ph_ps = [n.pitch for n in ph]
            best_ph_oct = min(
                (0, -12, 12, -24, 24),
                key=lambda o: (sum(1 for x in ph_ps if x + o < lo_p or x + o > hi_p), abs(o)),
            )
            if best_ph_oct != 0:
                ph = [pretty_midi.Note(n.velocity, n.pitch + best_ph_oct, n.start, n.end) for n in ph]

            meta, orig_s = phrase_to_soulx_meta(ph, f"{slug}_p{pi:03d}", lo_p, hi_p)
            tgt = dp.process(meta, None)

            best_wav = None
            best_score = (9999.0, 9999.0)
            for seed in (42, 137, 2026, 777):
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                with torch.no_grad():
                    wav = model.infer(
                        {"prompt": pt_data, "target": tgt},
                        auto_shift=False, pitch_shift=0, n_steps=32, cfg=2.4,
                        control="score", use_fp16=True,
                    ).squeeze().cpu().numpy().astype(np.float32)

                med_c, max_c, n_chk = check_phrase_f0_strict(wav, ph, orig_s, lo_p, hi_p)
                score = (max_c, med_c)
                if score < best_score:
                    best_score = score
                    best_wav = wav
                if (med_c <= 55.0 and max_c <= 110.0) or n_chk == 0:
                    break
                retries += 1

            wav = best_wav
            # Natural studio PSOLA note-centering (vibrato_keep=1.0: 100% human vibrato, ~1c median center)
            wav = pitch_lock_phrase_psola(wav, ph, orig_s, lo_p, hi_p, sr=SAMPLE_RATE, vibrato_keep=1.0)
            post_med, post_max, _ = check_phrase_f0_strict(wav, ph, orig_s, lo_p, hi_p)
            phrase_meds.append(post_med)
            phrase_maxs.append(post_max)
            if post_max > 15.0:
                flagged_phrases += 1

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

        dry_wav = os.path.join(twork, "vocal_dry.wav")
        wet_wav = os.path.join(twork, "vocal_wet.wav")
        sf.write(dry_wav, timeline, SAMPLE_RATE)
        add_concert_reverb_sox(dry_wav, wet_wav)

        mix_wav = os.path.join(twork, "mix.wav")
        mix_vocal_and_piano(wet_wav, backing_wav, mix_wav, vocal_db=0.0, piano_db=args.backing_db)
        out_flac = os.path.join(TRACKS_DIR, f"{slug}.flac")
        subprocess.run(["ffmpeg", "-y", "-i", mix_wav, "-c:a", "flac", out_flac], check=True, capture_output=True)

        # Remove bulky intermediate wavs to keep disk tidy
        for tmp_f in (backing_wav, dry_wav, wet_wav, mix_wav):
            if os.path.isfile(tmp_f):
                os.remove(tmp_f)

        med_all = float(np.median(phrase_meds)) if phrase_meds else 0.0
        p95_max = float(np.percentile(phrase_maxs, 95)) if phrase_maxs else 0.0
        max_all = float(np.max(phrase_maxs)) if phrase_maxs else 0.0
        size_mb = os.path.getsize(out_flac) / (1024 * 1024)
        elapsed = time.time() - t_track

        qa[slug] = {
            "title": title,
            "genre": item["genre"],
            "voice": voice,
            "backing": backing,
            "notes": len(shifted),
            "phrases": len(phrases),
            "oct_shift": oct_shift,
            "median_cents": round(med_all, 1),
            "p95_note_max_cents": round(p95_max, 1),
            "worst_note_cents": round(max_all, 1),
            "flagged_phrases": flagged_phrases,
            "retries": retries,
            "size_mb": round(size_mb, 1),
            "render_sec": round(elapsed, 1),
        }
        save_qa(qa)
        print(
            f"  DONE {out_flac} ({size_mb:.1f} MB, {elapsed:.0f}s) | "
            f"F0 med={med_all:.1f}c, p95_max={p95_max:.1f}c, flagged={flagged_phrases}, retries={retries}",
            flush=True,
        )


if __name__ == "__main__":
    main()
