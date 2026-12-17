"""Split a piano MIDI into monophonic melody + piano backing and render via SotorrioSolfege.sf2."""

import os
import subprocess
from typing import List, Tuple

import numpy as np
import pretty_midi
import soundfile as sf

SF2_VOCAL = "SotorrioSolfege.sf2"
SF2_PIANO = "/usr/share/sounds/sf2/FluidR3_GM.sf2"


def split_melody_and_backing(
    midi_path: str,
    melody_track: int = 0,
    chord_window_s: float = 0.045,
) -> Tuple[List[pretty_midi.Note], List[pretty_midi.Note], float]:
    """Extract top monophonic cantabile melody from melody_track; put all other notes in backing."""
    pm = pretty_midi.PrettyMIDI(midi_path)
    end_time = pm.get_end_time()

    upper_notes = sorted(
        pm.instruments[melody_track].notes,
        key=lambda n: (n.start, -n.pitch),
    )

    melody: List[pretty_midi.Note] = []
    backing: List[pretty_midi.Note] = []

    # Group simultaneous attacks in upper_notes; highest pitch -> melody, lower -> backing
    i = 0
    while i < len(upper_notes):
        group = [upper_notes[i]]
        t0 = upper_notes[i].start
        j = i + 1
        while j < len(upper_notes) and (upper_notes[j].start - t0) <= chord_window_s:
            group.append(upper_notes[j])
            j += 1
        group.sort(key=lambda n: -n.pitch)
        melody.append(
            pretty_midi.Note(
                velocity=group[0].velocity,
                pitch=group[0].pitch,
                start=group[0].start,
                end=group[0].end,
            )
        )
        for extra in group[1:]:
            backing.append(
                pretty_midi.Note(
                    velocity=extra.velocity,
                    pitch=extra.pitch,
                    start=extra.start,
                    end=extra.end,
                )
            )
        i = j

    # Ensure strictly monophonic melody (trim overlap at next note start)
    melody.sort(key=lambda n: n.start)
    for k in range(len(melody) - 1):
        if melody[k].end > melody[k + 1].start:
            melody[k].end = max(melody[k].start + 0.04, melody[k + 1].start - 0.005)

    # Add all other tracks (e.g. left-hand accompaniment) to backing
    for idx, inst in enumerate(pm.instruments):
        if idx == melody_track:
            continue
        for n in inst.notes:
            backing.append(
                pretty_midi.Note(
                    velocity=n.velocity,
                    pitch=n.pitch,
                    start=n.start,
                    end=n.end,
                )
            )

    return melody, backing, end_time


def save_single_track_midi(
    notes: List[pretty_midi.Note],
    out_path: str,
    program: int = 0,
    vel_scale: float = 1.0,
) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=program)
    for n in notes:
        v = int(np.clip(round(n.velocity * vel_scale), 1, 127))
        inst.notes.append(pretty_midi.Note(velocity=v, pitch=n.pitch, start=n.start, end=n.end))
    pm.instruments.append(inst)
    pm.write(out_path)


def render_fluidsynth(sf2_path: str, midi_path: str, wav_path: str, gain: float = 0.8) -> None:
    cmd = [
        "fluidsynth",
        "-ni",
        "-g", str(gain),
        "-r", "44100",
        "-F", wav_path,
        sf2_path,
        midi_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"fluidsynth failed:\n{res.stderr}\n{res.stdout}")


def mix_vocal_and_piano(
    vocal_wav: str,
    piano_wav: str,
    out_wav: str,
    vocal_db: float = 0.0,
    piano_db: float = -7.5,
) -> None:
    v, sr_v = sf.read(vocal_wav, dtype="float32")
    p, sr_p = sf.read(piano_wav, dtype="float32")
    assert sr_v == sr_p == 44100
    if v.ndim == 1:
        v = np.stack([v, v], axis=-1)
    if p.ndim == 1:
        p = np.stack([p, p], axis=-1)

    n = max(len(v), len(p))
    mix = np.zeros((n, 2), dtype=np.float32)

    # Normalize vocal and piano independently to clean reference RMS before applying relative balance
    v_rms = float(np.sqrt(np.mean(v ** 2))) + 1e-9
    p_rms = float(np.sqrt(np.mean(p ** 2))) + 1e-9
    v_norm = v * (0.14 / v_rms) * (10.0 ** (vocal_db / 20.0))
    p_norm = p * (0.14 / p_rms) * (10.0 ** (piano_db / 20.0))

    mix[: len(v_norm)] += v_norm
    mix[: len(p_norm)] += p_norm

    # Gentle soft limiter
    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix = np.tanh(mix / 0.92) * 0.92

    sf.write(out_wav, mix, 44100, subtype="PCM_16")
    print(f"Mixed {out_wav} ({n/44100:.2f}s, peak={np.max(np.abs(mix)):.3f})")


def main():
    midi_in = "demos/chopin_op9_no2.mid"
    os.makedirs("demos/chopin", exist_ok=True)

    melody, backing, end_t = split_melody_and_backing(midi_in, melody_track=0)
    print(f"Chopin Op. 9 No. 2: {len(melody)} melody notes, {len(backing)} piano backing notes ({end_t:.1f}s)")

    mel_mid = "demos/chopin/melody.mid"
    bak_mid = "demos/chopin/backing.mid"
    # Preset 1 = Sotorrio Solo Fem (ideal for Chopin's soprano cantabile line)
    save_single_track_midi(melody, mel_mid, program=1, vel_scale=1.0)
    # Piano backing (GM Acoustic Grand Piano, program 0, slightly softer dynamics)
    save_single_track_midi(backing, bak_mid, program=0, vel_scale=0.82)

    voc_wav = "demos/chopin/vocal_sf2.wav"
    bak_wav = "demos/chopin/piano_backing.wav"
    mix_wav = "demos/chopin/chopin_op9_no2_sf2.wav"

    print("Rendering melody with SotorrioSolfege.sf2 (Preset 1: Solo Female)...")
    render_fluidsynth(SF2_VOCAL, mel_mid, voc_wav, gain=0.9)

    print("Rendering piano backing with FluidR3_GM.sf2...")
    render_fluidsynth(SF2_PIANO, bak_mid, bak_wav, gain=0.7)

    mix_vocal_and_piano(voc_wav, bak_wav, mix_wav, vocal_db=0.0, piano_db=-7.5)


if __name__ == "__main__":
    main()
