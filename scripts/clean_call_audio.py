"""Clean the recorded call voices (Chi, Peng, Gang, Hu) for the dashboard.

Input:  assets/audio/raw/{Chi,Peng,Gang,Hu}.m4a, phone recordings, kept untouched.
Output: assets/audio/{chi,peng,gang,hu}.mp3, played by scripts/dashboard/cameras.html.

Steps for every clip:
1. decode to 48 kHz mono float,
2. remove the room noise with spectral gating (noisereduce), using a noise print from the
   silent part of the same recording (Chi's room noise is about 10 dB louder than the others),
3. high pass at 70 Hz to remove rumble and handling thumps,
4. trim to the spoken word (dropping the breath before Gang) with a short lead in and a natural tail,
   then fade both ends,
5. match how loud each word sounds, with the Zwicker loudness model for sounds that change over time
   (ISO 532-1, mosqito). Average loudness (LUFS) left Chi about 4 dB louder than Hu to the ear, because
   the hiss of "ch" and the burst of "g" count for more in hearing than in LUFS. The peak stays under
   -1.5 dBFS with a soft limiter,
6. encode MP3, which every browser plays.

The loudness helpers here are shared with scripts/make_sound_effects.py, so every sound on the page
is set on the same scale (VOICE_SONE).

Needs ffmpeg plus numpy, scipy, noisereduce, mosqito (and matplotlib for --check-dir). Not a GPU job.
No project venv has these, a throwaway one works:
  uv venv /tmp/audio-env && uv pip install -p /tmp/audio-env/bin/python \
      -i https://mirrors.aliyun.com/pypi/simple/ noisereduce mosqito matplotlib
Run: /tmp/audio-env/bin/python scripts/clean_call_audio.py [--check-dir DIR]   (DIR gets before and after pictures)
To re-record a call, replace the file in assets/audio/raw (same name) and run this again.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "assets/audio/raw"
OUT = ROOT / "assets/audio"
RATE = 48000
CLIPS = ["Chi", "Peng", "Gang", "Hu"]
VOICE_SONE = 30.0        # Zwicker loudness of the loud part of every call word, effects are set relative to it
PEAK = 10 ** (-1.5 / 20)
LEAD, TAIL = 0.020, 0.090    # seconds kept before the word starts and after it falls below the gate
FADE_IN, FADE_OUT = 0.012, 0.060
START_GATE, END_GATE = 18.0, 30.0   # dB under the loudest 5 ms of the cleaned word


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def envelope_db(x, win=0.010):
    n = int(win * RATE)
    frames = len(x) // n
    rms = np.sqrt(np.mean(x[: frames * n].reshape(frames, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms), n


def speech_span(x, start_db, end_db=None, win=0.010):
    """Start and end sample of the word: the run of frames around the loudest one that stays above
    `start_db` going back and above `end_db` going forward. Words start sharply and die away slowly,
    so the start gate is tighter. A breath before the word (Gang has one) stays under the start gate."""
    db, n = envelope_db(x, win)
    top = int(np.argmax(db))
    a = top
    while a > 0 and db[a - 1] > start_db:
        a -= 1
    b = top
    while b + 1 < len(db) and db[b + 1] > (start_db if end_db is None else end_db):
        b += 1
    return a * n, (b + 1) * n


def noise_print(x):
    """Room noise of one recording: everything outside the sound, minus the encoder's silent start."""
    db, _ = envelope_db(x)
    a, b = speech_span(x, np.median(db[6:]) + 6)       # wide span: word plus any breath next to it
    guard, skip = int(0.06 * RATE), int(0.06 * RATE)
    parts = [x[skip : max(skip, a - guard)], x[min(len(x), b + guard) : len(x) - int(0.02 * RATE)]]
    return np.concatenate(parts)


def soft_limit(x, ceiling):
    """Leave everything under 90 % of the ceiling alone, round off the few peaks above it."""
    knee = 0.9 * ceiling
    y = x.copy()
    over = np.abs(y) > knee
    room = ceiling - knee
    y[over] = np.sign(y[over]) * (knee + room * np.tanh((np.abs(y[over]) - knee) / room))
    return y


def loudness_sone(x, measure=None):
    """How loud a sound is to the ear: the Zwicker loudness (ISO 532-1, free field, samples read as pascal)
    reached or passed 5 % of the time while the sound plays (N5, the usual figure for short sounds).
    `measure` limits the analysis to a slice of seconds, for long music that repeats itself."""
    from mosqito.sq_metrics import loudness_zwtv
    if measure:
        x = x[int(measure[0] * RATE) : int(measure[1] * RATE)]
    pad = int(0.1 * RATE)                       # the model needs a moment of silence to settle
    n, _, _, t = loudness_zwtv(np.concatenate([np.zeros(pad), x, np.zeros(pad)]), RATE, field_type="free")
    inside = n[(t >= pad / RATE) & (t <= (pad + len(x)) / RATE)]
    return float(np.percentile(inside, 95))


def match_loudness(x, target_sone, ceiling=None, measure=None):
    """Scale `x` until it sounds `target_sone` loud. Loudness in sone grows about as gain ** 0.6,
    the soft limiter changes it a little, so a few rounds are needed."""
    ceiling = PEAK if ceiling is None else ceiling
    gain, y = 1.0, x
    for _ in range(4):
        y = soft_limit(x * gain, ceiling)
        now = loudness_sone(y, measure)
        if abs(now / target_sone - 1) < 0.01:
            break
        gain *= (target_sone / now) ** (1 / 0.6)
    return y


def write_audio(y, dest):
    """MP3 for short sounds (every browser), FLAC for the music loop (lossless, so it loops without a gap)."""
    codec = ["-c:a", "flac", "-compression_level", "8", "-sample_fmt", "s16"] if dest.suffix == ".flac" else ["-c:a", "libmp3lame", "-q:a", "2"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f64le", "-ar", str(RATE), "-ac", "1", "-i", "-",
                    *codec, "-map_metadata", "-1", str(dest)], input=y.astype("<f8").tobytes(), check=True)


def clean(x):
    import noisereduce
    x = x - np.mean(x)
    noise = noise_print(x)
    x = noisereduce.reduce_noise(y=x, sr=RATE, y_noise=noise, stationary=True, prop_decrease=0.95, n_fft=1024)
    x = sosfiltfilt(butter(4, 70, "highpass", fs=RATE, output="sos"), x)
    top = envelope_db(x, 0.005)[0].max()
    a, b = speech_span(x, top - START_GATE, top - END_GATE, 0.005)
    a, b = max(0, a - int(LEAD * RATE)), min(len(x), b + int(TAIL * RATE))
    x = x[a:b].copy()
    fi, fo = int(FADE_IN * RATE), int(FADE_OUT * RATE)
    x[:fi] *= np.sin(np.linspace(0, np.pi / 2, fi)) ** 2
    x[-fo:] *= np.cos(np.linspace(0, np.pi / 2, fo)) ** 2
    before = loudness_sone(x)
    return match_loudness(x, VOICE_SONE), a / RATE, b / RATE, before


def picture(clips, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(clips), 2, figsize=(13, 2.3 * len(clips)), squeeze=False)
    for row, (name, x) in zip(axes, clips.items()):
        t = np.arange(len(x)) / RATE
        row[0].plot(t, x, lw=0.4)
        row[0].set_ylim(-1, 1)
        row[0].set_title(f"{title} {name}  {len(x) / RATE:.2f} s")
        row[1].specgram(x + 1e-9, NFFT=1024, Fs=RATE, noverlap=768, vmin=-140, vmax=-20, cmap="magma")
        row[1].set_ylim(0, 16000)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-dir", type=Path, help="write before and after waveforms and spectrograms here")
    args = ap.parse_args()
    raw = {n: decode(RAW / f"{n}.m4a") for n in CLIPS}
    done = {}
    for n in CLIPS:
        y, a, b, before = clean(raw[n])
        done[n] = y
        dest = OUT / f"{n.lower()}.mp3"
        write_audio(y, dest)
        print(f"{n:5s} kept {a:.3f}-{b:.3f} s of {len(raw[n]) / RATE:.2f} s, {before:5.1f} -> "
              f"{loudness_sone(decode(dest)):5.1f} sone (after MP3), peak {20 * np.log10(np.abs(y).max()):5.1f} dBFS -> {dest.name}")
    if args.check_dir:
        args.check_dir.mkdir(parents=True, exist_ok=True)
        picture(raw, args.check_dir / "before.png", "raw")
        picture(done, args.check_dir / "after.png", "clean")


if __name__ == "__main__":
    main()
