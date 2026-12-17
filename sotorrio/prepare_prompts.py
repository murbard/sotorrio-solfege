"""Prepare clean SATB voice reference prompts for SoulX-Singer.

Uses:
- soprano: SoulX-Singer's lyric soprano studio vocal (zh_prompt.mp3)
- alto:    SoulX-Singer's rich warm mezzo/alto studio vocal (en_prompt.mp3)
- tenor:   SoulX-Singer's clean male studio vocal (zh_target.mp3)
- bass:    Formant-lowered (-11%) and pitch-lowered (-5 semitones) deep bass
           derived from zh_target.mp3 via Praat/Parselmouth Change gender.
"""

import json
import os
import shutil
import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
import soundfile as sf


PROMPT_DIR = "work/prompts"
AUDIO_SRC = "SoulX-Singer/example/audio"


def _copy_prompt(src_stem: str, dst_name: str):
    src_mp3 = os.path.join(AUDIO_SRC, f"{src_stem}.mp3")
    src_json = os.path.join(AUDIO_SRC, f"{src_stem}.json")
    dst_wav = os.path.join(PROMPT_DIR, f"{dst_name}.wav")
    dst_json = os.path.join(PROMPT_DIR, f"{dst_name}.json")

    y, sr = librosa.load(src_mp3, sr=24000, mono=True)
    # Normalize to -3 dBFS peak
    peak = np.max(np.abs(y))
    if peak > 1e-6:
        y = y / peak * 0.707
    sf.write(dst_wav, y, 24000)
    shutil.copyfile(src_json, dst_json)
    print(f"Prepared {dst_name}: {len(y)/24000:.2f}s -> {dst_wav}")


def _create_bass_prompt(src_stem: str, dst_name: str, semitone_shift: int = -5, formant_ratio: float = 0.89):
    src_mp3 = os.path.join(AUDIO_SRC, f"{src_stem}.mp3")
    src_json = os.path.join(AUDIO_SRC, f"{src_stem}.json")
    dst_wav = os.path.join(PROMPT_DIR, f"{dst_name}.wav")
    dst_json = os.path.join(PROMPT_DIR, f"{dst_name}.json")

    y, sr = librosa.load(src_mp3, sr=24000, mono=True)
    snd = parselmouth.Sound(y, sampling_frequency=sr)

    with open(src_json, "r", encoding="utf-8") as f:
        meta_list = json.load(f)
    meta = meta_list[0]
    f0_vals = np.array([float(x) for x in meta["f0"].split()])
    voiced = f0_vals[f0_vals > 0]
    orig_median = float(np.median(voiced))
    ratio = 2.0 ** (semitone_shift / 12.0)
    new_median = orig_median * ratio

    # Praat Change gender(min_pitch, max_pitch, formant_shift_ratio, new_pitch_median, pitch_range_factor, duration_factor)
    shifted = call(snd, "Change gender", 60.0, 450.0, formant_ratio, new_median, 1.0, 1.0)
    y_out = shifted.values[0].astype(np.float32)
    peak = np.max(np.abs(y_out))
    if peak > 1e-6:
        y_out = y_out / peak * 0.707
    sf.write(dst_wav, y_out, 24000)

    # Update metadata pitches & f0 to match shifted prompt
    new_meta = dict(meta)
    new_pitches = []
    for p in meta["note_pitch"].split():
        pi = int(p)
        new_pitches.append(str(max(0, pi + semitone_shift)) if pi > 0 else "0")
    new_meta["note_pitch"] = " ".join(new_pitches)
    new_f0 = [f"{(float(x) * ratio):.1f}" if float(x) > 0 else "0.0" for x in meta["f0"].split()]
    new_meta["f0"] = " ".join(new_f0)

    with open(dst_json, "w", encoding="utf-8") as f:
        json.dump([new_meta], f, ensure_ascii=False, indent=2)
    print(f"Prepared {dst_name}: median {orig_median:.1f}Hz -> {new_median:.1f}Hz ({semitone_shift} st) -> {dst_wav}")


def main():
    os.makedirs(PROMPT_DIR, exist_ok=True)
    _copy_prompt("zh_prompt", "soprano")
    _copy_prompt("en_prompt", "alto")
    _copy_prompt("zh_target", "tenor")
    _create_bass_prompt("zh_target", "bass", semitone_shift=-5, formant_ratio=0.89)


if __name__ == "__main__":
    main()
