"""Batch neural singing synthesis of Sotorrio solfege samples using SoulX-Singer.

Synthesizes all 4 SATB voices (bass, tenor, alto, soprano) across their native
human vocal ranges, with 2 independent takes per voice (for genuine multi-singer
choir blending and automatic best-take selection).
"""

import json
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch

# Ensure SoulX-Singer is importable
SOULX_DIR = os.path.abspath("SoulX-Singer")
if SOULX_DIR not in sys.path:
    sys.path.insert(0, SOULX_DIR)

from soulxsinger.utils.file_utils import load_config
from soulxsinger.utils.data_processor import DataProcessor
from cli.inference import build_model

from sotorrio.config import (
    SAMPLE_RATE,
    SYLLABLE_BY_PC,
    VOICE_NATIVE_RANGES,
)


PROMPT_DIR = "work/prompts"
RAW_DIR = "work/raw"

# Phrase synthesis geometry (seconds)
LEAD_SILENCE = 0.25
NOTE_DUR = 1.25
GAP_SILENCE = 0.35
NOTES_PER_BATCH = 6


def build_batch_meta(midi_notes: List[int], batch_id: str) -> Tuple[dict, List[Tuple[int, float, float]]]:
    """Construct SoulX-Singer target metadata JSON for a batch of isolated notes.

    Returns (meta_dict, list of (midi_note, start_sec, end_sec)).
    """
    durs = [f"{LEAD_SILENCE:.2f}"]
    phs = ["<SP>"]
    pitches = ["0"]
    types = ["1"]
    texts = ["<SP>"]

    spans: List[Tuple[int, float, float]] = []
    t = LEAD_SILENCE

    for m in midi_notes:
        syl = SYLLABLE_BY_PC[m % 12]
        start_t = t
        end_t = t + NOTE_DUR
        spans.append((m, start_t, end_t))

        durs.extend([f"{NOTE_DUR:.2f}", f"{GAP_SILENCE:.2f}"])
        phs.extend([syl.phoneme, "<SP>"])
        pitches.extend([str(m), "0"])
        types.extend(["2", "1"])
        texts.extend([syl.name, "<SP>"])
        t = end_t + GAP_SILENCE

    total_sec = sum(float(x) for x in durs)
    total_ms = int(round(total_sec * 1000))
    n_frames = int(round(total_sec * SAMPLE_RATE / 480))

    meta = {
        "index": batch_id,
        "language": "English",
        "time": [0, total_ms],
        "duration": " ".join(durs),
        "text": " ".join(texts),
        "phoneme": " ".join(phs),
        "note_pitch": " ".join(pitches),
        "note_type": " ".join(types),
        "f0": " ".join(["0.0"] * n_frames),
    }
    return meta, spans


def synthesize_voice(
    model: torch.nn.Module,
    dp: DataProcessor,
    voice: str,
    take: int,
    seed: int,
    n_steps: int = 32,
    cfg_scale: float = 3.0,
) -> None:
    lo, hi = VOICE_NATIVE_RANGES[voice]
    out_dir = os.path.join(RAW_DIR, f"{voice}_t{take}")
    os.makedirs(out_dir, exist_ok=True)

    prompt_wav = os.path.join(PROMPT_DIR, f"{voice}.wav")
    prompt_json = os.path.join(PROMPT_DIR, f"{voice}.json")
    with open(prompt_json, "r", encoding="utf-8") as f:
        pt_meta = json.load(f)[0]
    pt_data = dp.process(pt_meta, prompt_wav)

    all_notes = list(range(lo, hi + 1))
    # Check if already done
    missing = []
    for m in all_notes:
        syl = SYLLABLE_BY_PC[m % 12].name
        p = os.path.join(out_dir, f"midi_{m:03d}_{syl}.wav")
        if not os.path.isfile(p):
            missing.append(m)

    if not missing:
        print(f"[{voice} t{take}] All {len(all_notes)} notes already exist, skipping.")
        return

    print(f"[{voice} t{take}] Synthesizing {len(missing)} notes (MIDI {lo}..{hi}) with seed={seed}...")
    t_start = time.time()

    for b_idx in range(0, len(missing), NOTES_PER_BATCH):
        batch_notes = missing[b_idx : b_idx + NOTES_PER_BATCH]
        batch_id = f"{voice}_t{take}_b{b_idx}"
        target_meta, spans = build_batch_meta(batch_notes, batch_id)
        tgt_data = dp.process(target_meta, None)

        torch.manual_seed(seed + b_idx * 17)
        torch.cuda.manual_seed_all(seed + b_idx * 17)

        with torch.no_grad():
            audio = model.infer(
                {"prompt": pt_data, "target": tgt_data},
                auto_shift=False,
                pitch_shift=0,
                n_steps=n_steps,
                cfg=cfg_scale,
                control="score",
                use_fp16=True,
            )
        audio = audio.squeeze().cpu().numpy().astype(np.float32)

        # Slice each note with generous margins (-0.12s before, +0.18s after) for clean mastering
        for m, st, en in spans:
            syl = SYLLABLE_BY_PC[m % 12].name
            i0 = max(0, int(round((st - 0.12) * SAMPLE_RATE)))
            i1 = min(len(audio), int(round((en + 0.18) * SAMPLE_RATE)))
            clip = audio[i0:i1]
            out_path = os.path.join(out_dir, f"midi_{m:03d}_{syl}.wav")
            sf.write(out_path, clip, SAMPLE_RATE)

    elapsed = time.time() - t_start
    print(f"[{voice} t{take}] Done in {elapsed:.1f}s ({len(missing)} notes).")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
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

    voices = ["bass", "tenor", "alto", "soprano"]
    # 2 independent takes per voice (take 0 = primary solo, take 1 = choir partner / backup)
    for take, base_seed in [(0, 42), (1, 1337)]:
        for v_idx, voice in enumerate(voices):
            synthesize_voice(model, dp, voice, take=take, seed=base_seed + v_idx * 100)


if __name__ == "__main__":
    main()
