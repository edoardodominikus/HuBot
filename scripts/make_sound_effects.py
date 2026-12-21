"""Synthesize the dashboard's sound effects and the lift music played while HuBot reveals its hand.

Everything is made here from sine waves, FM and filtered noise: no samples, no recordings, no
third party music. The tune and chord changes are written for this project.

Output in assets/audio, played by scripts/dashboard/cameras.html:
  hu_wait.flac   lift music, a soft bossa loop of 16 bars that repeats without a seam, during a Hu push
  lift_ding.mp3  lift arrival "ding dong" when a Hu push starts
  hu_win.mp3     rising vibraphone run and a bright chord when the Hu push finishes, and after a Hu call
  tick.mp3       wood block, once for every second of the 3 second countdown
  go.mp3         short bell when the countdown ends and the arm starts
  stop.mp3       two falling notes when an arm job stops before it is finished

Loudness uses the same Zwicker scale as the recorded call voices (scripts/clean_call_audio.py), so the
levels below are relative to a spoken call. Needs the same packages as that script.
Run: python scripts/make_sound_effects.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_call_audio import (  # noqa: E402
    OUT,
    RATE,
    VOICE_SONE,
    decode,
    loudness_sone,
    match_loudness,
    write_audio,
)

RNG = np.random.default_rng(20261217)       # fixed, so every run writes the same files
TEMPO = 104
BEAT = 60 / TEMPO
BAR = 4 * BEAT


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tline(dur):
    return np.arange(int(dur * RATE)) / RATE


def envelope(t, dur, attack, decay, release):
    """Attack, then exponential decay while the note is held, then a short release after `dur`."""
    e = np.minimum(t / attack, 1.0) * np.exp(-t / decay)
    after = t > dur
    e[after] *= np.exp(-(t[after] - dur) / release)
    return e


def band(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], "bandpass", fs=RATE, output="sos"), x)


def lowpass(x, f):
    return sosfilt(butter(2, f, "lowpass", fs=RATE, output="sos"), x)


# Instruments: each returns a mono note of `dur` seconds plus its release tail
def epiano(m, dur):
    """Electric piano: FM pair with a brightness that fades, plus a short metallic tine at the start."""
    f, t = hz(m), tline(dur + 0.4)
    index = 1.8 * np.exp(-t / 0.35) + 0.25
    tone = np.sin(2 * np.pi * f * t + index * np.sin(2 * np.pi * f * t))
    tine = 0.15 * np.sin(2 * np.pi * f * 7.02 * t) * np.exp(-t / 0.025)
    return (tone + tine) * envelope(t, dur, 0.004, 1.4, 0.09)


def vibes(m, dur, decay=1.6):
    """Vibraphone: sine with a fading fourth partial and the slow tremolo of the motor."""
    f, t = hz(m), tline(dur + 0.6)
    tone = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t / 0.08)
    trem = 1 - 0.22 * (0.5 + 0.5 * np.sin(2 * np.pi * 5.2 * t))
    return tone * trem * envelope(t, dur, 0.003, decay, 0.25)


def bass(m, dur):
    f, t = hz(m), tline(dur + 0.15)
    tone = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.08 * np.sin(6 * np.pi * f * t)
    return tone * envelope(t, dur, 0.006, 0.9, 0.05)


def bell(f, dur, decay=1.2):
    """Struck bell: inharmonic partials, the high ones die first."""
    t = tline(dur)
    parts = [(1.0, 1.0, decay), (2.0, 0.5, decay * 0.6), (2.76, 0.35, decay * 0.35), (5.4, 0.15, decay * 0.15)]
    s = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t / d) for r, a, d in parts)
    return s * np.minimum(t / 0.002, 1.0)


def noise_hit(dur, lo, hi, decay, attack=0.002):
    t = tline(dur)
    return band(RNG.standard_normal(len(t)), lo, hi) * np.minimum(t / attack, 1.0) * np.exp(-t / decay)


def place(track, sound, at, gain=1.0, fade=0.03):
    """Mix `sound` into `track` at `at` seconds. Its last `fade` seconds die away, so a note cut while
    it still rings does not click."""
    n = min(int(fade * RATE), len(sound) // 2)
    sound = sound.copy()
    sound[len(sound) - n :] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2
    i = int(round(at * RATE))
    n = min(len(sound), len(track) - i)
    track[i : i + n] += gain * sound[:n]


def reverb(x, seconds=0.9, wet=0.2, circular=False):
    """Small room: decaying filtered noise as the impulse response. Circular for the loop, so the
    echo of the last bar lands on the first one."""
    t = tline(seconds)
    ir = lowpass(RNG.standard_normal(len(t)), 5000) * np.exp(-t / (seconds / 5))
    ir /= np.sqrt(np.sum(ir ** 2))
    echo = fftconvolve(x, ir)
    if circular:
        dry = x
        wrapped = echo[: len(x)].copy()
        wrapped[: len(echo) - len(x)] += echo[len(x) :]
        echo = wrapped
    else:
        dry = np.concatenate([x, np.zeros(len(ir) - 1)])
    return (1 - wet) * dry + wet * echo


# The tune: (bass root, chord voicing) per half bar, in F major
F, F7, Gm, C7, Am, D7, D7b9, Bb, Bbm6 = (
    (41, [57, 60, 64, 67]), (41, [57, 60, 63, 67]), (43, [58, 62, 65, 69]), (36, [58, 62, 64, 69]),
    (45, [55, 60, 64, 67]), (38, [54, 57, 60, 64]), (38, [54, 57, 60, 63]), (46, [57, 62, 65, 69]),
    (46, [58, 61, 65, 67]))
CHANGES = [[F], [F], [Gm], [C7], [Am], [D7], [Gm], [C7], [F], [F7], [Bb], [Bbm6], [Am], [D7b9], [Gm, C7], [F]]
# Melody: (beat in bar, length in beats, midi note) for each of the 16 bars
MELODY = [
    [(0, 1.5, 69), (1.5, .5, 72), (2, 1, 76), (3, 1, 74)], [(0, 3, 72)],
    [(0, 1, 70), (1, .5, 74), (1.5, 1.5, 77), (3, 1, 76)], [(0, 1.5, 76), (1.5, .5, 74), (2, 1, 72), (3, 1, 70)],
    [(0, 1.5, 72), (1.5, 1.5, 76), (3, 1, 79)], [(0, 2, 78), (2, .5, 76), (2.5, 1.5, 74)],
    [(0, 1, 70), (1, 1, 74), (2, 2, 77)], [(0, 3, 76)],
    [(0, 1.5, 81), (1.5, .5, 79), (2, 1, 76), (3, 1, 72)], [(0, 2, 75), (2, 1, 72), (3, 1, 69)],
    [(0, 1.5, 74), (1.5, .5, 77), (2, 2, 81)], [(0, 1.5, 73), (1.5, 1.5, 77), (3, 1, 79)],
    [(0, 1.5, 76), (1.5, .5, 72), (2, 2, 69)], [(0, 1, 78), (1, 1, 75), (2, 1, 72), (3, 1, 69)],
    [(0, 1, 70), (1, 1, 74), (2, 1, 76), (3, 1, 79)], [(0, 3, 77)],
]


def lift_music():
    """16 bars of soft bossa: vibraphone tune, electric piano comping, bass, shaker and rim clicks."""
    length = len(CHANGES) * BAR
    track = np.zeros(int((length + 3) * RATE))
    for b, (chords, tune) in enumerate(zip(CHANGES, MELODY)):
        t0 = b * BAR
        for k, (root, voicing) in enumerate(chords):
            beats = 4 / len(chords)
            c0 = t0 + k * beats * BEAT
            fifth = root + 7
            pattern = [(0, 1.5, root), (1.5, .5, fifth), (2, 1.5, fifth), (3.5, .5, root)] if beats == 4 else \
                      [(0, 1.5, root), (1.5, .5, fifth)]
            for at, d, m in pattern:
                place(track, bass(m, d * BEAT * 0.9), c0 + at * BEAT, 0.55)
            comp = [(0, 1.0), (1.5, 1.0), (3, 0.8)] if beats == 4 else [(0, 1.0), (1.5, 0.4)]
            if b % 2 and beats == 4:
                comp = [(0.5, 1.0), (2, 1.0), (3.5, 0.4)]
            for at, d in comp:
                for i, m in enumerate(voicing):      # a few ms between the fingers, like a real hand
                    place(track, epiano(m, d * BEAT), c0 + at * BEAT + 0.006 * i, 0.075)
        for at, d, m in tune:
            place(track, vibes(m, d * BEAT * 0.95), t0 + at * BEAT, 0.33)
        for s in range(16):                          # shaker on every sixteenth, pushed on the off beats
            place(track, noise_hit(0.08, 4500, 11000, 0.025, 0.006), t0 + s * BEAT / 4, 0.05 if s % 2 else 0.028)
    for b in range(0, len(CHANGES), 2):              # bossa clave on rim clicks, two bars long
        for e in (0, 3, 6, 10, 13):
            click = noise_hit(0.05, 1400, 3200, 0.012) + 0.5 * np.sin(2 * np.pi * 1700 * tline(0.05)) * np.exp(-tline(0.05) / 0.01)
            place(track, click, b * BAR + e * BEAT / 2, 0.16)
    n = int(round(length * RATE))
    loop = track[:n].copy()
    loop[: len(track) - n] += track[n:]             # notes ringing past the end continue at the start
    loop = reverb(loop, 1.2, 0.22, circular=True)
    return loop - np.mean(loop)


def lift_ding():
    """Two struck bells, high then low, like a lift arriving."""
    x = np.zeros(int(2.0 * RATE))
    place(x, bell(hz(81), 1.6, 1.1), 0.0)
    place(x, bell(hz(77), 1.5, 1.3), 0.42)
    return reverb(x, 0.9, 0.2)


def hu_win():
    """Quick vibraphone run up an F major ninth, then the chord on electric piano with two bells on top."""
    x = np.zeros(int(3.0 * RATE))
    run = [65, 69, 72, 76, 79, 81, 84, 88]
    for i, m in enumerate(run):
        place(x, vibes(m, 0.25, 0.6), i * 0.065, 0.5)
    at = len(run) * 0.065
    for i, m in enumerate([41, 53, 57, 60, 64, 67, 69]):
        place(x, epiano(m, 1.2) if m > 50 else bass(m, 1.4), at + 0.008 * i, 0.22 if m > 50 else 0.5)
    place(x, bell(hz(89), 1.8, 0.9), at, 0.25)
    place(x, bell(hz(96), 1.6, 0.7), at + 0.12, 0.15)
    swell = noise_hit(1.6, 6000, 14000, 0.45, 0.25)
    place(x, swell, at - 0.2, 0.04, fade=0.4)
    return reverb(x, 1.2, 0.25)


def tick():
    x, t = np.zeros(int(0.15 * RATE)), tline(0.15)
    s = np.sin(2 * np.pi * 1250 * t) * np.exp(-t / 0.03) + 0.4 * np.sin(2 * np.pi * 3300 * t) * np.exp(-t / 0.012)
    place(x, (s + 0.3 * noise_hit(0.15, 1500, 6000, 0.004)) * np.minimum(t / 0.001, 1), 0)
    return x


def go():
    x = np.zeros(int(0.9 * RATE))
    place(x, bell(hz(84), 0.9, 0.35), 0)
    place(x, bell(hz(91), 0.8, 0.3), 0.07, 0.6)
    return x


def stop():
    """Two falling notes, soft square tone: clearly a notice, not an alarm."""
    x = np.zeros(int(0.8 * RATE))
    for i, m in enumerate((76, 72)):
        t = tline(0.35)
        f = hz(m)
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 3, 5, 7))
        place(x, lowpass(tone, 2500) * envelope(t, 0.18, 0.005, 0.5, 0.05), i * 0.2)
    return x


# Level of each sound against a spoken call (VOICE_SONE). The music sits well under the voices so a
# call or a spoken instruction is clear over it.
SOUNDS = {
    "hu_wait.flac": (lift_music, 0.33),
    "lift_ding.mp3": (lift_ding, 0.85),
    "hu_win.mp3": (hu_win, 1.0),
    "tick.mp3": (tick, 0.5),
    "go.mp3": (go, 0.7),
    "stop.mp3": (stop, 0.8),
}


def main():
    for name, (make, share) in SOUNDS.items():
        x = make()
        long = len(x) > 10 * RATE
        y = match_loudness(x, VOICE_SONE * share, measure=(0, 2 * 4 * BAR) if long else None)
        if not long:                                  # fade the very end, the reverb tail is long
            fo = int(0.05 * RATE)
            y[-fo:] *= np.linspace(1, 0, fo)
        dest = OUT / name
        write_audio(y, dest)
        got = loudness_sone(decode(dest), (0, 2 * 4 * BAR) if long else None)
        print(f"{name:14s} {len(y) / RATE:5.2f} s  {got:5.1f} sone (call voice {VOICE_SONE:.0f})  "
              f"peak {20 * np.log10(np.abs(y).max()):5.1f} dBFS  {dest.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
