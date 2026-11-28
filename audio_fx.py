"""
Pure Python + NumPy offline audio DSP & mixing utilities.
No ffmpeg or external audio binaries required.
"""

import io
import wave
import lameenc
import numpy as np
import soundfile as sf


def read_wav_pcm(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Read WAV bytes and return (mono int16 numpy array, sample_rate)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16)
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.int16) - 128) * 256
    else:
        data = np.frombuffer(frames, dtype=np.int16)

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1).astype(np.int16)

    return data, framerate


def write_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono int16 numpy array into WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.clip(samples, -32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def resample_float(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resampler for float32 audio."""
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    duration = len(samples) / src_rate
    new_len = max(1, int(round(duration * dst_rate)))
    x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def resample_int16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    return np.clip(resample_float(samples.astype(np.float32), src_rate, dst_rate), -32768, 32767).astype(np.int16)


def _time_stretch_ola(x: np.ndarray, factor: float, win_size: int = 1024, hop_a: int = 256) -> np.ndarray:
    """Simple overlap-add time-stretcher (factor > 1 lengthens, < 1 shortens)."""
    if abs(factor - 1.0) < 1e-3 or len(x) < win_size * 2:
        return x
    hop_s = max(32, int(round(hop_a * factor)))
    win = np.hanning(win_size).astype(np.float32)
    n_frames = max(1, (len(x) - win_size) // hop_a + 1)
    out_len = (n_frames - 1) * hop_s + win_size
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    for i in range(n_frames):
        src_start = i * hop_a
        dst_start = i * hop_s
        frame = x[src_start : src_start + win_size]
        if len(frame) < win_size:
            frame = np.pad(frame, (0, win_size - len(frame)))
        out[dst_start : dst_start + win_size] += frame * win
        norm[dst_start : dst_start + win_size] += win

    mask = norm > 1e-5
    out[mask] /= norm[mask]
    return out


def pitch_shift(samples: np.ndarray, semitones: float) -> np.ndarray:
    """Shift pitch by `semitones` (-6 to +6) while keeping duration nearly constant."""
    if abs(semitones) < 0.1 or len(samples) < 2048:
        return samples
    ratio = 2.0 ** (semitones / 12.0)
    x = samples.astype(np.float32)
    # Time-stretch by ratio, then resample by 1/ratio to restore original duration
    stretched = _time_stretch_ola(x, ratio)
    new_len = len(samples)
    x_old = np.linspace(0.0, 1.0, len(stretched), endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    shifted = np.interp(x_new, x_old, stretched)
    return np.clip(shifted, -32768, 32767).astype(np.int16)


def _fft_bandpass(x: np.ndarray, rate: int, low_hz: float, high_hz: float) -> np.ndarray:
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / rate)
    spec = np.fft.rfft(x)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    spec[~mask] *= 0.03
    return np.fft.irfft(spec, n=n).astype(np.float32)


def apply_voice_fx(samples: np.ndarray, rate: int, fx: str) -> np.ndarray:
    """Apply offline voice effect: none, reverb, radio, phone, robot."""
    if not fx or fx == "none" or len(samples) == 0:
        return samples

    x = samples.astype(np.float32)

    if fx == "reverb":
        out = x.copy()
        for delay_ms, decay in ((45, 0.35), (90, 0.22), (150, 0.14), (230, 0.08)):
            d = int(rate * delay_ms / 1000.0)
            if d < len(x):
                out[d:] += x[:-d] * decay
        x = out
    elif fx == "radio":
        x = _fft_bandpass(x, rate, 220.0, 4200.0)
        x = np.tanh(x / 12000.0) * 18000.0
    elif fx == "phone":
        x = _fft_bandpass(x, rate, 350.0, 3200.0)
        x = np.tanh(x / 10000.0) * 16000.0
    elif fx == "robot":
        t = np.arange(len(x), dtype=np.float32) / rate
        carrier = np.sin(2.0 * np.pi * 65.0 * t)
        x = x * (0.45 + 0.55 * carrier)

    return np.clip(x, -32768, 32767).astype(np.int16)


def normalize_and_fade(samples: np.ndarray, rate: int, normalize: bool = True, fade_ms: int = 25) -> np.ndarray:
    """Peak-normalize audio and apply smooth fade-in / fade-out."""
    if len(samples) == 0:
        return samples
    x = samples.astype(np.float32)

    if normalize:
        peak = float(np.max(np.abs(x)))
        if peak > 100.0:
            target = 28000.0
            x = x * (target / peak)

    fade_samples = min(len(x) // 4, int(rate * fade_ms / 1000.0))
    if fade_samples > 1:
        ramp_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        ramp_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        x[:fade_samples] *= ramp_in
        x[-fade_samples:] *= ramp_out

    return np.clip(x, -32768, 32767).astype(np.int16)


def mix_background_music(
    speech: np.ndarray,
    speech_rate: int,
    bgm_wav_bytes: bytes,
    bgm_volume: float = 0.25,
    ducking: bool = True,
) -> np.ndarray:
    """Loop/trim local .wav BGM under speech with optional automatic ducking."""
    bgm, bgm_rate = read_wav_pcm(bgm_wav_bytes)
    if len(bgm) == 0:
        return speech

    bgm_f = resample_float(bgm.astype(np.float32), bgm_rate, speech_rate)
    # Peak-normalize BGM before scaling
    bgm_peak = float(np.max(np.abs(bgm_f)))
    if bgm_peak > 100.0:
        bgm_f = bgm_f * (22000.0 / bgm_peak)

    # Tile/trim to match speech length
    reps = int(np.ceil(len(speech) / len(bgm_f)))
    bgm_looped = np.tile(bgm_f, reps)[: len(speech)]

    speech_f = speech.astype(np.float32)
    gain = np.full(len(speech), float(bgm_volume), dtype=np.float32)

    if ducking and len(speech) > 0:
        # Smooth speech envelope over ~150ms windows to duck BGM while speaking
        win = max(1, int(speech_rate * 0.15))
        abs_s = np.abs(speech_f)
        kernel = np.ones(win, dtype=np.float32) / win
        env = np.convolve(abs_s, kernel, mode="same")
        speaking = np.clip(env / 3500.0, 0.0, 1.0)
        gain = gain * (1.0 - 0.65 * speaking)

    mixed = speech_f + bgm_looped * gain
    return np.clip(mixed, -32768, 32767).astype(np.int16)


def encode_mp3_bytes(samples: np.ndarray, sample_rate: int, bitrate: int = 128) -> bytes:
    """Encode mono int16 PCM array to MP3 bytes using lameenc."""
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_quality(2)
    pcm = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
    return bytes(encoder.encode(pcm) + encoder.flush())


def encode_ogg_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono int16 PCM array to OGG Vorbis bytes using soundfile."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(samples, -32768, 32767).astype(np.int16), sample_rate, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def generate_ambient_wav(preset: str, duration_sec: float = 10.0, sample_rate: int = 22050) -> bytes:
    """Generate a seamless looping procedural ambient .wav track (rain, coffee, lofi)."""
    n = int(round(duration_sec * sample_rate))
    rng = np.random.default_rng(42)

    if preset == "rain":
        white = rng.normal(0.0, 1.0, n).astype(np.float32)
        # Pink-ish filter via cumulative/moving average blend
        b1 = np.convolve(white, np.ones(12, dtype=np.float32) / 12.0, mode="same")
        b2 = np.convolve(white, np.ones(60, dtype=np.float32) / 60.0, mode="same")
        sig = 0.25 * white + 0.45 * b1 + 0.65 * b2
        sig = sig / (np.max(np.abs(sig)) + 1e-6) * 11000.0
    elif preset == "coffee":
        white = rng.normal(0.0, 1.0, n).astype(np.float32)
        rumble = np.convolve(white, np.ones(140, dtype=np.float32) / 140.0, mode="same")
        mid = np.convolve(white, np.ones(35, dtype=np.float32) / 35.0, mode="same")
        t = np.arange(n, dtype=np.float32) / sample_rate
        mod = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.2 * t)
        sig = (rumble * 1.4 + mid * 0.5) * mod
        sig = sig / (np.max(np.abs(sig)) + 1e-6) * 10500.0
    else:  # lofi warm pad
        t = np.arange(n, dtype=np.float32) / sample_rate
        half = n // 2
        pad = np.zeros(n, dtype=np.float32)
        # Seamless 2-chord progression: Cmaj7 -> Fmaj7
        for freqs, start, end in (
            ([130.81, 164.81, 196.00, 246.94], 0, half),
            ([174.61, 220.00, 261.63, 329.63], half, n),
        ):
            seg_t = t[start:end]
            chord = sum(np.sin(2.0 * np.pi * f * seg_t) for f in freqs) / len(freqs)
            env = np.sin(np.pi * np.linspace(0.0, 1.0, end - start, dtype=np.float32)) ** 0.35
            pad[start:end] = chord * env
        lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.4 * t)
        sig = pad * lfo * 14000.0

    # Crossfade edges (0.2s) for seamless looping
    xf = min(n // 10, int(sample_rate * 0.2))
    if xf > 1:
        fade = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        sig[:xf] = sig[:xf] * fade + sig[-xf:] * (1.0 - fade)
        sig[-xf:] = sig[:xf]

    return write_wav_bytes(np.clip(sig, -32768, 32767).astype(np.int16), sample_rate)
