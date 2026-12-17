#!/usr/bin/env python3
"""
Audio Unique — Audio Fingerprint Reshaping CLI
==============================================

Applies a 9-stage DSP chain to reshape an audio file's digital fingerprint
while preserving natural listening quality.

Transformations:
1. Time stretching (Phase Vocoder, ±3-7%)
2. Micro pitch shifting (±50 cents)
3. 3-band parametric EQ (biquad filters)
4. Stereo Chorus / Flanger
5. Sub-threshold noise floor (-40 to -50 dB)
6. FFT convolution reverb
7. Slapback delay
8. Mid/Side stereo width
9. Silence trim, random padding, and peak normalization

Dependencies:
    pip install numpy scipy librosa soundfile pydub

System dependencies:
    - ffmpeg (for MP3, M4A, AAC, and other compressed formats)
"""

import os
import sys
import random
import argparse
import time
import numpy as np
from scipy import signal as scipy_signal
from scipy.signal import lfilter
from typing import Tuple, Optional

# ============================================================
# LIBRARY IMPORTS
# ============================================================

try:
    import librosa
    import soundfile as sf
except ImportError:
    print("Error: Install required libraries:")
    print("  pip install librosa soundfile numpy scipy")
    sys.exit(1)

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    print("Warning: pydub is not installed. MP3/M4A support is disabled.")
    print("  pip install pydub")


# ============================================================
# CONSTANTS & CONFIGURATION
# ============================================================

# Parameter randomization ranges
PITCH_SHIFT_CENTS_MIN = -50    # minimum pitch shift in cents
PITCH_SHIFT_CENTS_MAX = 50     # maximum pitch shift in cents

TEMPO_CHANGE_MIN = 0.93        # 7% slower
TEMPO_CHANGE_MAX = 1.07        # 7% faster

NOISE_LEVEL_DB_MIN = -50       # minimum noise floor (dB)
NOISE_LEVEL_DB_MAX = -40       # maximum noise floor (dB)

PAD_SILENCE_MIN = 0.1          # minimum leading silence (seconds)
PAD_SILENCE_MAX = 0.5          # maximum leading silence (seconds)

REVERB_DECAY_MIN = 0.1         # minimum reverb decay (seconds)
REVERB_DECAY_MAX = 0.8         # maximum reverb decay (seconds)

DELAY_MS_MIN = 10              # minimum slapback delay (ms)
DELAY_MS_MAX = 35              # maximum slapback delay (ms)

# EQ defaults
LOW_CUT_FREQ = 60              # low-shelf reference frequency (Hz)
HIGH_CUT_FREQ = 15000          # high-shelf reference frequency (Hz)
MID_BOOST_FREQ = 1000          # peaking EQ default center frequency (Hz)
MID_BOOST_GAIN_DB = 2.0        # mid boost gain (dB)
LOW_CUT_GAIN_DB = -2.0         # low-shelf cut (dB)
HIGH_CUT_GAIN_DB = -3.0        # high-shelf cut (dB)

# Chorus / Flanger ranges
CHORUS_RATE_MIN = 0.5          # minimum LFO rate (Hz)
CHORUS_RATE_MAX = 2.0          # maximum LFO rate (Hz)
CHORUS_DEPTH_MIN = 0.001       # minimum modulation depth (seconds)
CHORUS_DEPTH_MAX = 0.004       # maximum modulation depth (seconds)
CHORUS_MIX_MIN = 0.05          # minimum wet mix
CHORUS_MIX_MAX = 0.15          # maximum wet mix


# ============================================================
# UTILITIES
# ============================================================

def db_to_linear(db: float) -> float:
    """Convert decibels to a linear gain scalar."""
    return 10.0 ** (db / 20.0)


def linear_to_db(linear: float) -> float:
    """Convert a linear amplitude value to decibels."""
    if linear <= 0:
        return -np.inf
    return 20.0 * np.log10(linear)


def generate_random_params() -> dict:
    """
    Generate a randomized set of DSP parameters for all stages.
    Each invocation yields a distinct parameter fingerprint.
    """
    return {
        # Vocal removal (optional, runs first)
        'remove_vocals': False,
        'vocal_strength': 0.94,

        # Pitch shifting
        'pitch_cents': random.uniform(PITCH_SHIFT_CENTS_MIN, PITCH_SHIFT_CENTS_MAX),

        # Tempo
        'tempo_rate': random.uniform(TEMPO_CHANGE_MIN, TEMPO_CHANGE_MAX),

        # Parametric EQ
        'low_cut_db': random.uniform(LOW_CUT_GAIN_DB * 1.5, LOW_CUT_GAIN_DB * 0.5),
        'high_cut_db': random.uniform(HIGH_CUT_GAIN_DB * 1.5, HIGH_CUT_GAIN_DB * 0.5),
        'mid_boost_db': random.uniform(MID_BOOST_GAIN_DB * 0.5, MID_BOOST_GAIN_DB * 1.5),
        'mid_freq': random.uniform(800, 2000),

        # Chorus / Flanger
        'chorus_enabled': random.choice([True, True, False]),  # 66% chance
        'chorus_rate': random.uniform(CHORUS_RATE_MIN, CHORUS_RATE_MAX),
        'chorus_depth': random.uniform(CHORUS_DEPTH_MIN, CHORUS_DEPTH_MAX),
        'chorus_mix': random.uniform(CHORUS_MIX_MIN, CHORUS_MIX_MAX),

        # Noise floor
        'noise_level_db': random.uniform(NOISE_LEVEL_DB_MIN, NOISE_LEVEL_DB_MAX),
        'noise_type': random.choice(['white', 'pink', 'vinyl']),

        # Reverb / Delay
        'reverb_enabled': random.choice([True, True, False]),
        'reverb_decay': random.uniform(REVERB_DECAY_MIN, REVERB_DECAY_MAX),
        'reverb_damping': random.uniform(0.3, 0.7),
        'delay_enabled': random.choice([True, False]),
        'delay_ms': random.uniform(DELAY_MS_MIN, DELAY_MS_MAX),
        'delay_gain': random.uniform(0.1, 0.3),
        'delay_channel': random.choice(['left', 'right', 'both']),

        # Silence padding
        'pad_start': random.uniform(PAD_SILENCE_MIN, PAD_SILENCE_MAX),
        'pad_end': random.uniform(0.05, 0.2),

        # Stereo processing
        'stereo_width': random.uniform(0.9, 1.2),
    }


def print_params(params: dict):
    """Print the active DSP parameter set in a readable table."""
    print("\n" + "=" * 60)
    print("  APPLIED DSP PARAMETERS")
    print("=" * 60)
    if params.get('remove_vocals'):
        print(f"  Vocal remover:    enabled (strength={params.get('vocal_strength', 0.94):.2f})")
    else:
        print("  Vocal remover:    disabled")
    print(f"  Pitch shift:      {params['pitch_cents']:+.1f} cents")
    print(f"  Tempo change:     {(params['tempo_rate'] - 1) * 100:+.1f}%")
    print(f"  EQ low shelf:     {params['low_cut_db']:.1f} dB @ <{LOW_CUT_FREQ} Hz")
    print(f"  EQ high shelf:    {params['high_cut_db']:.1f} dB @ >{HIGH_CUT_FREQ} Hz")
    print(f"  EQ mid peak:      {params['mid_boost_db']:+.1f} dB @ {params['mid_freq']:.0f} Hz")

    if params['chorus_enabled']:
        print(
            f"  Chorus:           rate={params['chorus_rate']:.2f} Hz, "
            f"depth={params['chorus_depth'] * 1000:.1f} ms, mix={params['chorus_mix'] * 100:.0f}%"
        )
    else:
        print("  Chorus:           disabled")

    print(f"  Noise floor:      {params['noise_level_db']:.1f} dB ({params['noise_type']})")

    if params['reverb_enabled']:
        print(
            f"  Reverb:           decay={params['reverb_decay']:.2f} s, "
            f"damping={params['reverb_damping']:.2f}"
        )
    else:
        print("  Reverb:           disabled")

    if params['delay_enabled']:
        print(
            f"  Slapback delay:   {params['delay_ms']:.1f} ms, "
            f"gain={params['delay_gain']:.2f}, channel={params['delay_channel']}"
        )
    else:
        print("  Slapback delay:   disabled")

    print(f"  Lead padding:     {params['pad_start']:.2f} s")
    print(f"  Tail padding:     {params['pad_end']:.2f} s")
    print(f"  Stereo width:     {params['stereo_width']:.2f}x")
    print("=" * 60 + "\n")


# ============================================================
# DSP MODULES
# ============================================================

def apply_vocal_removal(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Frequency-selective STFT Mid/Side vocal remover.
    Preserves sub-bass/kick (< 140 Hz) and stereo instrumentation while
    suppressing center-panned vocals across 160 Hz - 6 kHz.
    """
    if not params.get('remove_vocals', False):
        return audio

    strength = float(np.clip(params.get('vocal_strength', 0.94), 0.0, 1.0))

    # Mono fallback: attenuate primary vocal formant bands
    if audio.ndim == 1:
        out = _apply_peaking_eq(audio, sr, 1100.0, -10.0 * strength, 0.85)
        out = _apply_peaking_eq(out, sr, 2700.0, -8.0 * strength, 1.1)
        return out

    nperseg = 2048
    noverlap = 1536
    freqs, _, z_left = scipy_signal.stft(audio[0], fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    _, _, z_right = scipy_signal.stft(audio[1], fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)

    mid = 0.5 * (z_left + z_right)
    side = 0.5 * (z_left - z_right)

    # Smooth vocal-band frequency weights
    w_freq = np.zeros_like(freqs)
    ramp_lo = (freqs >= 140.0) & (freqs <= 240.0)
    w_freq[ramp_lo] = 0.5 - 0.5 * np.cos(np.pi * (freqs[ramp_lo] - 140.0) / 100.0)
    w_freq[(freqs > 240.0) & (freqs <= 5600.0)] = 1.0
    ramp_hi = (freqs > 5600.0) & (freqs <= 8500.0)
    w_freq[ramp_hi] = 1.0 - 0.55 * (0.5 - 0.5 * np.cos(np.pi * (freqs[ramp_hi] - 5600.0) / 2900.0))
    w_freq[freqs > 8500.0] = 0.25
    w_freq = w_freq[:, np.newaxis]

    e_mid = np.abs(mid) ** 2
    e_side = np.abs(side) ** 2
    center_ratio = e_mid / (e_mid + e_side + 1e-12)

    center_mask = np.clip((center_ratio - 0.35) / 0.65, 0.0, 1.0)
    mid_gain = np.clip(1.0 - strength * w_freq * (center_mask ** 1.25), 0.0, 1.0)

    bleed_mask = np.clip((center_ratio - 0.80) / 0.20, 0.0, 1.0)
    side_gain = 1.0 - 0.16 * strength * w_freq * bleed_mask

    new_mid = mid * mid_gain
    new_side = side * side_gain

    _, out_l = scipy_signal.istft(new_mid + new_side, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    _, out_r = scipy_signal.istft(new_mid - new_side, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)

    orig_len = audio.shape[1]
    return np.stack([out_l[:orig_len], out_r[:orig_len]])


def apply_pitch_shift(audio: np.ndarray, sr: int, cents: float) -> np.ndarray:
    """
    Micro pitch shifting via librosa without changing duration.

    Args:
        audio: Mono (N,) or multi-channel (C, N) float array.
        sr: Sample rate in Hz.
        cents: Pitch shift in cents (-50..+50).
    """
    if abs(cents) < 1.0:
        return audio

    n_steps = cents / 100.0

    if audio.ndim == 1:
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

    channels = [
        librosa.effects.pitch_shift(audio[ch], sr=sr, n_steps=n_steps)
        for ch in range(audio.shape[0])
    ]
    min_len = min(len(c) for c in channels)
    return np.stack([c[:min_len] for c in channels])


def apply_time_stretch(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """
    Phase Vocoder time stretching preserving pitch while changing speed.

    Args:
        audio: Mono (N,) or multi-channel (C, N) float array.
        sr: Sample rate in Hz.
        rate: Speed multiplier (0.93..1.07).
    """
    if abs(rate - 1.0) < 0.005:
        return audio

    if audio.ndim == 1:
        return librosa.effects.time_stretch(audio, rate=rate)

    channels = [
        librosa.effects.time_stretch(audio[ch], rate=rate)
        for ch in range(audio.shape[0])
    ]
    min_len = min(len(c) for c in channels)
    return np.stack([c[:min_len] for c in channels])


def apply_eq(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    3-band parametric equalizer using biquad filters:
    - Low-shelf attenuation
    - High-shelf attenuation
    - Peaking mid-band boost
    """
    result = audio.copy()
    mid_freq = params['mid_freq']
    mid_gain = params['mid_boost_db']
    q_factor = 1.5

    if result.ndim == 1:
        result = _apply_shelf_filter(result, sr, LOW_CUT_FREQ * 2, params['low_cut_db'], 'low')
        result = _apply_shelf_filter(result, sr, HIGH_CUT_FREQ / 2, params['high_cut_db'], 'high')
        result = _apply_peaking_eq(result, sr, mid_freq, mid_gain, q_factor)
    else:
        for ch in range(result.shape[0]):
            result[ch] = _apply_shelf_filter(result[ch], sr, LOW_CUT_FREQ * 2, params['low_cut_db'], 'low')
            result[ch] = _apply_shelf_filter(result[ch], sr, HIGH_CUT_FREQ / 2, params['high_cut_db'], 'high')
            result[ch] = _apply_peaking_eq(result[ch], sr, mid_freq, mid_gain, q_factor)

    return result


def _apply_shelf_filter(
    audio: np.ndarray, sr: int, freq: float, gain_db: float, shelf_type: str
) -> np.ndarray:
    """Apply a biquad low-shelf or high-shelf filter (Audio EQ Cookbook)."""
    safe_freq = min(freq, sr * 0.45)
    w0 = 2 * np.pi * safe_freq / sr
    a_amp = 10.0 ** (gain_db / 40.0)
    alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)

    if shelf_type == 'low':
        b0 = a_amp * ((a_amp + 1) - (a_amp - 1) * np.cos(w0) + 2 * np.sqrt(a_amp) * alpha)
        b1 = 2 * a_amp * ((a_amp - 1) - (a_amp + 1) * np.cos(w0))
        b2 = a_amp * ((a_amp + 1) - (a_amp - 1) * np.cos(w0) - 2 * np.sqrt(a_amp) * alpha)
        a0 = (a_amp + 1) + (a_amp - 1) * np.cos(w0) + 2 * np.sqrt(a_amp) * alpha
        a1 = -2 * ((a_amp - 1) + (a_amp + 1) * np.cos(w0))
        a2 = (a_amp + 1) + (a_amp - 1) * np.cos(w0) - 2 * np.sqrt(a_amp) * alpha
    else:
        b0 = a_amp * ((a_amp + 1) + (a_amp - 1) * np.cos(w0) + 2 * np.sqrt(a_amp) * alpha)
        b1 = -2 * a_amp * ((a_amp - 1) + (a_amp + 1) * np.cos(w0))
        b2 = a_amp * ((a_amp + 1) + (a_amp - 1) * np.cos(w0) - 2 * np.sqrt(a_amp) * alpha)
        a0 = (a_amp + 1) - (a_amp - 1) * np.cos(w0) + 2 * np.sqrt(a_amp) * alpha
        a1 = 2 * ((a_amp - 1) - (a_amp + 1) * np.cos(w0))
        a2 = (a_amp + 1) - (a_amp - 1) * np.cos(w0) - 2 * np.sqrt(a_amp) * alpha

    b = np.array([b0 / a0, b1 / a0, b2 / a0])
    a = np.array([1.0, a1 / a0, a2 / a0])
    return lfilter(b, a, audio)


def _apply_peaking_eq(
    audio: np.ndarray, sr: int, freq: float, gain_db: float, q_factor: float
) -> np.ndarray:
    """Apply a biquad peaking (bell) filter around a center frequency."""
    safe_freq = min(freq, sr * 0.45)
    w0 = 2 * np.pi * safe_freq / sr
    a_amp = 10.0 ** (gain_db / 40.0)
    alpha = np.sin(w0) / (2.0 * q_factor)

    b0 = 1 + alpha * a_amp
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * a_amp
    a0 = 1 + alpha / a_amp
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / a_amp

    b = np.array([b0 / a0, b1 / a0, b2 / a0])
    a = np.array([1.0, a1 / a0, a2 / a0])
    return lfilter(b, a, audio)


def apply_chorus(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Modulated delay-line Chorus / Flanger effect with per-channel LFO phase offset.
    """
    if not params['chorus_enabled']:
        return audio

    rate = params['chorus_rate']
    depth = params['chorus_depth']
    mix = params['chorus_mix']

    base_delay = 0.007  # 7 ms center delay
    max_delay_samples = int((base_delay + depth) * sr) + 2

    if audio.ndim == 1:
        return _chorus_mono(audio, sr, rate, depth, base_delay, max_delay_samples, mix)

    result = np.zeros_like(audio)
    for ch in range(audio.shape[0]):
        phase_offset = ch * np.pi / 3.0
        result[ch] = _chorus_mono(
            audio[ch], sr, rate, depth, base_delay, max_delay_samples, mix, phase_offset
        )
    return result


def _chorus_mono(
    audio: np.ndarray,
    sr: int,
    rate: float,
    depth: float,
    base_delay: float,
    max_delay_samples: int,
    mix: float,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Single-channel modulated delay-line chorus with linear interpolation."""
    n_samples = len(audio)
    output = np.zeros(n_samples)

    t = np.arange(n_samples) / sr
    lfo = np.sin(2 * np.pi * rate * t + phase_offset)

    delay_samples = (base_delay + depth * lfo) * sr
    delay_samples = np.clip(delay_samples, 1, max_delay_samples - 1)

    buffer = np.zeros(max_delay_samples)

    for i in range(n_samples):
        buffer[i % max_delay_samples] = audio[i]

        read_pos = i - delay_samples[i]
        if read_pos < 0:
            read_pos += max_delay_samples

        idx_int = int(read_pos) % max_delay_samples
        idx_frac = read_pos - int(read_pos)
        idx_next = (idx_int + 1) % max_delay_samples
        delayed = buffer[idx_int] * (1 - idx_frac) + buffer[idx_next] * idx_frac

        output[i] = audio[i] * (1 - mix) + delayed * mix

    return output


def generate_noise(n_samples: int, sr: int, noise_type: str) -> np.ndarray:
    """
    Generate normalized noise in [-1, 1] of type 'white', 'pink', or 'vinyl'.
    """
    if noise_type == 'white':
        noise = np.random.randn(n_samples)

    elif noise_type == 'pink':
        white = np.random.randn(n_samples)
        fft_white = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
        freqs[0] = 1.0
        pink_filter = 1.0 / np.sqrt(freqs)
        pink_filter[0] = 0.0
        noise = np.fft.irfft(fft_white * pink_filter, n=n_samples)

    elif noise_type == 'vinyl':
        base_noise = generate_noise(n_samples, sr, 'pink') * 0.3
        n_clicks = int(n_samples / sr * random.uniform(2, 8))
        click_positions = np.random.randint(0, n_samples, n_clicks)
        for pos in click_positions:
            click_len = random.randint(max(1, int(sr * 0.0005)), max(2, int(sr * 0.003)))
            click = np.random.randn(click_len) * random.uniform(0.3, 1.0)
            end_pos = min(pos + click_len, n_samples)
            base_noise[pos:end_pos] += click[:end_pos - pos]
        noise = base_noise

    else:
        noise = np.random.randn(n_samples)

    max_val = np.max(np.abs(noise))
    if max_val > 0:
        noise = noise / max_val

    return noise


def apply_noise(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """Mix a subtle sub-threshold noise floor (-40 to -50 dB) into the signal."""
    noise_level = db_to_linear(params['noise_level_db'])

    if audio.ndim == 1:
        noise = generate_noise(len(audio), sr, params['noise_type'])
        return audio + noise * noise_level

    n_samples = audio.shape[1]
    result = audio.copy()
    for ch in range(audio.shape[0]):
        noise = generate_noise(n_samples, sr, params['noise_type'])
        result[ch] = audio[ch] + noise * noise_level
    return result


def generate_reverb_ir(sr: int, decay_time: float, damping: float) -> np.ndarray:
    """Generate a synthetic damped exponential decay impulse response (IR)."""
    ir_length = max(64, int(sr * decay_time))
    t = np.arange(ir_length) / sr

    decay_curve = np.exp(-3.0 * t / decay_time)
    noise = np.random.randn(ir_length)

    damp_window = max(1, int(sr * damping * 0.001))
    if damp_window > 1:
        kernel = np.ones(damp_window) / damp_window
        noise = np.convolve(noise, kernel, mode='same')

    ir = noise * decay_curve
    ir[0] = 1.0
    max_val = np.max(np.abs(ir))
    if max_val > 0:
        ir = ir / max_val

    return ir


def apply_reverb(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """Apply synthetic room reverb using fast FFT convolution."""
    if not params['reverb_enabled']:
        return audio

    decay = params['reverb_decay']
    damping = params['reverb_damping']
    wet_mix = 0.15

    if audio.ndim == 1:
        ir = generate_reverb_ir(sr, decay, damping)
        wet = scipy_signal.fftconvolve(audio, ir, mode='full')[:len(audio)]
        return audio * (1 - wet_mix) + wet * wet_mix

    result = np.zeros_like(audio)
    for ch in range(audio.shape[0]):
        ir_ch = generate_reverb_ir(sr, decay * (1 + ch * 0.1), damping)
        wet = scipy_signal.fftconvolve(audio[ch], ir_ch, mode='full')[:len(audio[ch])]
        result[ch] = audio[ch] * (1 - wet_mix) + wet * wet_mix
    return result


def apply_delay(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """Apply a subtle slapback delay (10-35 ms) to left, right, or both channels."""
    if not params['delay_enabled']:
        return audio

    delay_samples = int(params['delay_ms'] * sr / 1000.0)
    gain = params['delay_gain']
    target_channel = params['delay_channel']

    if audio.ndim == 1:
        result = np.zeros((2, len(audio)))
        result[0] = audio.copy()
        result[1] = audio.copy()

        delayed = np.zeros_like(audio)
        delayed[delay_samples:] = audio[:-delay_samples] * gain

        if target_channel == 'left':
            result[0] += delayed
        elif target_channel == 'right':
            result[1] += delayed
        else:
            result[0] += delayed
            offset = delay_samples + int(delay_samples * 0.3)
            delayed2 = np.zeros_like(audio)
            delayed2[offset:] = audio[:-offset] * gain * 0.7
            result[1] += delayed2

        return result

    result = audio.copy()
    delayed = np.zeros_like(audio[0])
    delayed[delay_samples:] = audio[0][:-delay_samples] * gain

    if target_channel == 'left':
        result[0] += delayed
    elif target_channel == 'right':
        delayed_r = np.zeros_like(audio[1])
        delayed_r[delay_samples:] = audio[1][:-delay_samples] * gain
        result[1] += delayed_r
    else:
        result[0] += delayed
        delayed_r = np.zeros_like(audio[1])
        delayed_r[delay_samples:] = audio[1][:-delay_samples] * gain * 0.7
        result[1] += delayed_r

    return result


def apply_stereo_width(audio: np.ndarray, params: dict) -> np.ndarray:
    """Adjust stereo width via Mid/Side processing."""
    if audio.ndim == 1:
        return audio

    width = params['stereo_width']
    mid = (audio[0] + audio[1]) / 2.0
    side = ((audio[0] - audio[1]) / 2.0) * width

    result = np.zeros_like(audio)
    result[0] = mid + side
    result[1] = mid - side
    return result


def trim_and_pad(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """Trim leading/trailing silence jointly across channels and add randomized padding."""
    pad_start_samples = int(params['pad_start'] * sr)
    pad_end_samples = int(params['pad_end'] * sr)
    threshold = 0.01

    if audio.ndim == 1:
        abs_audio = np.abs(audio)
        start_idx = 0
        for i in range(len(abs_audio)):
            if abs_audio[i] > threshold:
                start_idx = max(0, i - int(sr * 0.01))
                break

        end_idx = len(audio)
        for i in range(len(abs_audio) - 1, -1, -1):
            if abs_audio[i] > threshold:
                end_idx = min(len(audio), i + int(sr * 0.01))
                break

        trimmed = audio[start_idx:end_idx]
        pad_start = np.zeros(pad_start_samples)
        pad_end = np.zeros(pad_end_samples)
        return np.concatenate([pad_start, trimmed, pad_end])

    abs_audio = np.max(np.abs(audio), axis=0)
    start_idx = 0
    for i in range(len(abs_audio)):
        if abs_audio[i] > threshold:
            start_idx = max(0, i - int(sr * 0.01))
            break

    end_idx = audio.shape[1]
    for i in range(len(abs_audio) - 1, -1, -1):
        if abs_audio[i] > threshold:
            end_idx = min(audio.shape[1], i + int(sr * 0.01))
            break

    trimmed = audio[:, start_idx:end_idx]
    pad_start = np.zeros((audio.shape[0], pad_start_samples))
    pad_end = np.zeros((audio.shape[0], pad_end_samples))
    return np.concatenate([pad_start, trimmed, pad_end], axis=1)


def normalize_audio(audio: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """Normalize audio to target peak level (default -1.0 dBFS) with clip-safe limiting."""
    target_linear = db_to_linear(target_db)
    peak = np.max(np.abs(audio))

    if peak > 0:
        gain = target_linear / peak
        gain = min(gain, 1.0 / peak) if peak > target_linear else gain
        audio = audio * gain

    return np.clip(audio, -1.0, 1.0)


# ============================================================
# AUDIO I/O & MAIN PIPELINE
# ============================================================

def load_audio(input_path: str) -> Tuple[np.ndarray, int]:
    """
    Load an audio file (WAV, FLAC, OGG via soundfile; MP3, M4A, AAC, Opus via pydub+ffmpeg).

    Returns:
        Tuple of (audio_data, sample_rate) where audio_data has shape (channels, samples) or (samples,).
    """
    ext = os.path.splitext(input_path)[1].lower()

    if ext in ['.wav', '.flac', '.ogg']:
        audio, sr = sf.read(input_path, always_2d=False)
        if audio.ndim == 2:
            audio = audio.T
        return audio, sr

    if ext == '.mp3':
        if not PYDUB_AVAILABLE:
            raise ValueError("pydub is required to load MP3 files: pip install pydub")

        audio_seg = AudioSegment.from_mp3(input_path)
        sr = audio_seg.frame_rate
        channels = audio_seg.channels
        samples = np.array(audio_seg.get_array_of_samples(), dtype=np.float32)

        bit_depth = audio_seg.sample_width * 8
        samples = samples / (2 ** (bit_depth - 1))

        if channels == 2:
            audio = np.stack([samples[0::2], samples[1::2]])
        else:
            audio = samples
        return audio, sr

    if ext in ['.m4a', '.aac', '.wma', '.opus']:
        if not PYDUB_AVAILABLE:
            raise ValueError(f"pydub is required to load {ext} files: pip install pydub")

        audio_seg = AudioSegment.from_file(input_path)
        sr = audio_seg.frame_rate
        channels = audio_seg.channels
        samples = np.array(audio_seg.get_array_of_samples(), dtype=np.float32)

        bit_depth = audio_seg.sample_width * 8
        samples = samples / (2 ** (bit_depth - 1))

        if channels == 2:
            audio = np.stack([samples[0::2], samples[1::2]])
        else:
            audio = samples
        return audio, sr

    raise ValueError(f"Unsupported audio format: {ext}")


def save_audio(audio: np.ndarray, sr: int, output_path: str, format: Optional[str] = None):
    """Save audio array to WAV, FLAC, OGG, or 320 kbps MP3."""
    ext = os.path.splitext(output_path)[1].lower()

    if ext in ['.wav', '.flac', '.ogg']:
        audio_out = audio.T if audio.ndim == 2 else audio
        sf.write(output_path, audio_out, sr)
        return

    if ext == '.mp3':
        if not PYDUB_AVAILABLE:
            wav_path = output_path.replace('.mp3', '.wav')
            print(f"Warning: pydub is not installed. Saving as WAV instead: {wav_path}")
            audio_out = audio.T if audio.ndim == 2 else audio
            sf.write(wav_path, audio_out, sr)
            return

        if audio.ndim == 2:
            left = (audio[0] * 32767).astype(np.int16)
            right = (audio[1] * 32767).astype(np.int16)
            interleaved = np.empty(len(left) + len(right), dtype=np.int16)
            interleaved[0::2] = left
            interleaved[1::2] = right
            audio_seg = AudioSegment(
                data=interleaved.tobytes(),
                sample_width=2,
                frame_rate=sr,
                channels=2,
            )
        else:
            samples = (audio * 32767).astype(np.int16)
            audio_seg = AudioSegment(
                data=samples.tobytes(),
                sample_width=2,
                frame_rate=sr,
                channels=1,
            )

        audio_seg.export(output_path, format='mp3', bitrate='320k')
        return

    audio_out = audio.T if audio.ndim == 2 else audio
    sf.write(output_path, audio_out, sr)


def process_audio(
    input_path: str,
    output_path: str,
    params: Optional[dict] = None,
    verbose: bool = True,
) -> dict:
    """
    Execute the complete DSP pipeline on an audio file and save the output.
    """
    start_time = time.time()

    if params is None:
        params = generate_random_params()

    if verbose:
        print("\nAudio Unique CLI v2.0")
        print(f"  Input:  {input_path}")
        print(f"  Output: {output_path}")
        print_params(params)

    # Step 1: Load
    if verbose:
        print("Loading audio file...", end=" ", flush=True)
    audio, sr = load_audio(input_path)
    original_duration = len(audio) / sr if audio.ndim == 1 else audio.shape[1] / sr
    if verbose:
        channels = 1 if audio.ndim == 1 else audio.shape[0]
        print(f"OK ({original_duration:.1f}s, {channels}ch, {sr} Hz)")

    # Step 1b: Optional Vocal Removal (must run before spatial/time effects)
    if params.get('remove_vocals', False):
        if verbose:
            print("Vocal removal (STFT Mid/Side)...", end=" ", flush=True)
        audio = apply_vocal_removal(audio, sr, params)
        if verbose:
            print(f"OK (strength={params.get('vocal_strength', 0.94):.2f})")

    # Step 2: Time Stretching
    if verbose:
        print("Time stretching...", end=" ", flush=True)
    audio = apply_time_stretch(audio, sr, params['tempo_rate'])
    if verbose:
        print(f"OK (rate={params['tempo_rate']:.3f})")

    # Step 3: Pitch Shifting
    if verbose:
        print("Pitch shifting...", end=" ", flush=True)
    audio = apply_pitch_shift(audio, sr, params['pitch_cents'])
    if verbose:
        print(f"OK ({params['pitch_cents']:+.1f} cents)")

    # Step 4: Parametric EQ
    if verbose:
        print("Parametric EQ...", end=" ", flush=True)
    audio = apply_eq(audio, sr, params)
    if verbose:
        print("OK")

    # Step 5: Chorus / Flanger
    if verbose:
        status = "enabled" if params['chorus_enabled'] else "disabled"
        print(f"Stereo chorus ({status})...", end=" ", flush=True)
    audio = apply_chorus(audio, sr, params)
    if verbose:
        print("OK")

    # Step 6: Noise Injection
    if verbose:
        print(f"Noise floor ({params['noise_type']})...", end=" ", flush=True)
    audio = apply_noise(audio, sr, params)
    if verbose:
        print(f"OK ({params['noise_level_db']:.1f} dB)")

    # Step 7: FFT Reverb
    if verbose:
        status = "enabled" if params['reverb_enabled'] else "disabled"
        print(f"FFT reverb ({status})...", end=" ", flush=True)
    audio = apply_reverb(audio, sr, params)
    if verbose:
        print("OK")

    # Step 8: Slapback Delay
    if verbose:
        status = "enabled" if params['delay_enabled'] else "disabled"
        print(f"Slapback delay ({status})...", end=" ", flush=True)
    audio = apply_delay(audio, sr, params)
    if verbose:
        print("OK")

    # Step 9: Stereo Width
    if verbose:
        print("Stereo width...", end=" ", flush=True)
    audio = apply_stereo_width(audio, params)
    if verbose:
        print(f"OK ({params['stereo_width']:.2f}x)")

    # Step 10: Trim & Pad
    if verbose:
        print("Trim & pad...", end=" ", flush=True)
    audio = trim_and_pad(audio, sr, params)
    if verbose:
        print("OK")

    # Step 11: Peak Normalization
    if verbose:
        print("Normalization...", end=" ", flush=True)
    audio = normalize_audio(audio, target_db=-1.0)
    if verbose:
        print("OK")

    # Step 12: Export
    if verbose:
        print("Saving output...", end=" ", flush=True)
    save_audio(audio, sr, output_path)
    if verbose:
        print("OK")

    elapsed = time.time() - start_time
    new_duration = len(audio) / sr if audio.ndim == 1 else audio.shape[1] / sr
    file_size = os.path.getsize(output_path) / (1024 * 1024)

    if verbose:
        print(f"\nDone in {elapsed:.1f}s")
        print(f"  Duration:  {original_duration:.1f}s -> {new_duration:.1f}s")
        print(f"  File size: {file_size:.2f} MB\n")

    return params


# ============================================================
# CLI ENTRY POINT
# ============================================================

def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Audio Unique — reshape an audio file digital fingerprint via DSP',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python audio_unique.py input.mp3 output.mp3
  python audio_unique.py input.mp3 instrumental.mp3 --remove-vocals
  python audio_unique.py input.wav output.flac --seed 42
  python audio_unique.py input.mp3 output.wav --pitch 25 --tempo 1.05
  python audio_unique.py input.flac output.mp3 --no-chorus --no-reverb
        """,
    )

    parser.add_argument('input', help='Path to input audio file')
    parser.add_argument('output', help='Path to output audio file')

    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducible parameter generation',
    )
    parser.add_argument(
        '--pitch',
        type=float,
        default=None,
        help=f'Pitch shift in cents ({PITCH_SHIFT_CENTS_MIN}..{PITCH_SHIFT_CENTS_MAX})',
    )
    parser.add_argument(
        '--tempo',
        type=float,
        default=None,
        help=f'Tempo rate multiplier ({TEMPO_CHANGE_MIN}..{TEMPO_CHANGE_MAX})',
    )
    parser.add_argument(
        '--noise-db',
        type=float,
        default=None,
        help=f'Noise floor level in dB ({NOISE_LEVEL_DB_MIN}..{NOISE_LEVEL_DB_MAX})',
    )
    parser.add_argument(
        '--noise-type',
        choices=['white', 'pink', 'vinyl'],
        default=None,
        help='Noise texture type',
    )
    parser.add_argument(
        '--remove-vocals',
        action='store_true',
        help='Remove center-panned vocals while preserving bass & stereo music (STFT Mid/Side)',
    )
    parser.add_argument(
        '--vocal-strength',
        type=float,
        default=0.94,
        help='Vocal suppression strength from 0.0 to 1.0 (default: 0.94)',
    )
    parser.add_argument('--no-chorus', action='store_true', help='Disable stereo chorus')
    parser.add_argument('--no-reverb', action='store_true', help='Disable reverb')
    parser.add_argument('--no-delay', action='store_true', help='Disable slapback delay')
    parser.add_argument('--quiet', '-q', action='store_true', help='Suppress console output')

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: File not found: {args.input}")
        sys.exit(1)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    params = generate_random_params()

    if args.pitch is not None:
        params['pitch_cents'] = args.pitch
    if args.tempo is not None:
        params['tempo_rate'] = args.tempo
    if args.noise_db is not None:
        params['noise_level_db'] = args.noise_db
    if args.noise_type is not None:
        params['noise_type'] = args.noise_type
    if args.remove_vocals:
        params['remove_vocals'] = True
        params['vocal_strength'] = args.vocal_strength
    if args.no_chorus:
        params['chorus_enabled'] = False
    if args.no_reverb:
        params['reverb_enabled'] = False
    if args.no_delay:
        params['delay_enabled'] = False

    verbose = not args.quiet

    try:
        process_audio(args.input, args.output, params=params, verbose=verbose)
    except Exception as exc:
        print(f"\nProcessing error: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
