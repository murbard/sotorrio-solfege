"""44.1 kHz accompaniment rendering (Salamander C5 Grand Piano) and stereo mixing."""

import subprocess
from typing import List

import numpy as np
import pretty_midi
import soundfile as sf

from sotorrio.config import SALAMANDER_SF2


def build_pedaled_backing_midi(
    backing_notes: List[pretty_midi.Note],
    out_path: str,
) -> None:
    """Apply expressive accompaniment voicing + syncopated CC64 sustain pedaling."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=0)

    notes = sorted(backing_notes, key=lambda n: (n.start, n.pitch))

    groups: List[List[pretty_midi.Note]] = []
    i = 0
    while i < len(notes):
        g = [notes[i]]
        t0 = notes[i].start
        j = i + 1
        while j < len(notes) and (notes[j].start - t0) <= 0.04:
            g.append(notes[j])
            j += 1
        groups.append(g)
        i = j

    pedal_times: List[float] = []
    last_pedal_t = -10.0

    for g in groups:
        t0 = g[0].start
        min_p = min(n.pitch for n in g)
        is_bass_beat = (min_p <= 53 and (t0 - last_pedal_t) >= 0.75) or ((t0 - last_pedal_t) >= 1.25)

        if is_bass_beat:
            pedal_times.append(t0)
            last_pedal_t = t0

        for idx_in_g, n in enumerate(sorted(g, key=lambda x: x.pitch)):
            if is_bass_beat and idx_in_g == 0 and n.pitch <= 55:
                vel = 64
            elif idx_in_g == len(g) - 1:
                vel = 52
            else:
                vel = 45

            roll = idx_in_g * 0.004
            inst.notes.append(
                pretty_midi.Note(
                    velocity=vel,
                    pitch=n.pitch,
                    start=n.start + roll,
                    end=max(n.end, n.start + roll + 0.20),
                )
            )

    for k, pt in enumerate(pedal_times):
        if k > 0:
            inst.control_changes.append(
                pretty_midi.ControlChange(number=64, value=0, time=max(0.0, pt - 0.015))
            )
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=127, time=pt + 0.035)
        )

    if notes:
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=0, time=notes[-1].end + 0.8)
        )

    pm.instruments.append(inst)
    pm.write(out_path)


def render_salamander(midi_path: str, wav_path: str) -> None:
    """Render a MIDI file through Salamander C5 Grand Piano at 44,100 Hz."""
    cmd = [
        "fluidsynth",
        "-ni",
        "-g", "1.1",
        "-r", "44100",
        "-o", "synth.reverb.active=1",
        "-o", "synth.reverb.room-size=0.65",
        "-o", "synth.reverb.damp=0.45",
        "-o", "synth.reverb.level=0.55",
        "-F", wav_path,
        SALAMANDER_SF2,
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
    piano_db: float = -2.0,
) -> None:
    """RMS-normalize and mix 44.1 kHz vocal and accompaniment tracks with soft limiting."""
    v, sr_v = sf.read(vocal_wav, dtype="float32")
    p, sr_p = sf.read(piano_wav, dtype="float32")
    if sr_v != 44100 or sr_p != 44100:
        raise ValueError(f"Expected 44100 Hz inputs, got vocal={sr_v} Hz, backing={sr_p} Hz")
    if v.ndim == 1:
        v = np.stack([v, v], axis=-1)
    if p.ndim == 1:
        p = np.stack([p, p], axis=-1)

    n = max(len(v), len(p))
    mix = np.zeros((n, 2), dtype=np.float32)

    v_rms = float(np.sqrt(np.mean(v ** 2))) + 1e-9
    p_rms = float(np.sqrt(np.mean(p ** 2))) + 1e-9
    v_norm = v * (0.14 / v_rms) * (10.0 ** (vocal_db / 20.0))
    p_norm = p * (0.14 / p_rms) * (10.0 ** (piano_db / 20.0))

    mix[: len(v_norm)] += v_norm
    mix[: len(p_norm)] += p_norm

    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix = np.tanh(mix / 0.92) * 0.92

    sf.write(out_wav, mix, 44100, subtype="PCM_16")
