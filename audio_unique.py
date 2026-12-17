#!/usr/bin/env python3
"""
Аудио Уникализатор (Audio Fingerprint Bypass Tool)
===================================================

Применяет набор DSP-трансформаций к аудиофайлу для изменения его
цифровой сигнатуры (fingerprint), сохраняя при этом высокое качество
воспроизведения для слушателя.

Трансформации:
1. Микро-питч шифтинг (±50 центов)
2. Time stretching (±3-7%)
3. Эквалайзер + спектральная маскировка (Chorus/Flanger)
4. Шумовой фон (-40...-50 dB)
5. Пространственная обработка (Reverb/Delay)
6. Обрезка + Padding

Зависимости:
    pip install numpy scipy librosa soundfile pydub

Системные зависимости:
    - ffmpeg (для поддержки MP3 и других форматов)

Автор: Senior DSP Engineer
"""

import os
import sys
import random
import argparse
import time
import numpy as np
from scipy import signal as scipy_signal
from scipy.signal import butter, sosfilt, lfilter
from typing import Tuple, Optional

# ============================================================
# ИМПОРТ БИБЛИОТЕК С ОБРАБОТКОЙ ОШИБОК
# ============================================================

try:
    import librosa
    import soundfile as sf
except ImportError:
    print("Ошибка: Установите необходимые библиотеки:")
    print("  pip install librosa soundfile numpy scipy")
    sys.exit(1)

try:
    import pydub
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    print("Предупреждение: pydub не установлен. MP3 поддержка ограничена.")
    print("  pip install pydub")


# ============================================================
# КОНСТАНТЫ И КОНФИГУРАЦИЯ
# ============================================================

# Диапазоны параметров для рандомизации
PITCH_SHIFT_CENTS_MIN = -50    # минимальный сдвиг в центах
PITCH_SHIFT_CENTS_MAX = 50     # максимальный сдвиг в центах

TEMPO_CHANGE_MIN = 0.93        # замедление на 7%
TEMPO_CHANGE_MAX = 1.07        # ускорение на 7%

NOISE_LEVEL_DB_MIN = -50       # минимальный уровень шума (dB)
NOISE_LEVEL_DB_MAX = -40       # максимальный уровень шума (dB)

PAD_SILENCE_MIN = 0.1          # минимальная пауза перед началом (сек)
PAD_SILENCE_MAX = 0.5          # максимальная пауза перед началом (сек)

REVERB_DECAY_MIN = 0.1         # минимальное время затухания реверба (сек)
REVERB_DECAY_MAX = 0.8         # максимальное время затухания реверба (сек)

DELAY_MS_MIN = 10              # минимальная задержка (мс)
DELAY_MS_MAX = 35              # максимальная задержка (мс)

# EQ параметры
LOW_CUT_FREQ = 60              # частота среза низких (Гц)
HIGH_CUT_FREQ = 15000          # частота среза высоких (Гц)
MID_BOOST_FREQ = 1000          # центральная частота буста (Гц)
MID_BOOST_GAIN_DB = 2.0        # усиление средних (dB)
LOW_CUT_GAIN_DB = -2.0         # подавление низких (dB)
HIGH_CUT_GAIN_DB = -3.0        # подавление высоких (dB)

# Chorus/Flanger параметры
CHORUS_RATE_MIN = 0.5          # минимальная скорость модуляции (Гц)
CHORUS_RATE_MAX = 2.0          # максимальная скорость модуляции (Гц)
CHORUS_DEPTH_MIN = 0.001       # минимальная глубина (сек)
CHORUS_DEPTH_MAX = 0.004       # максимальная глубина (сек)
CHORUS_MIX_MIN = 0.05          # минимальная доля эффекта
CHORUS_MIX_MAX = 0.15          # максимальная доля эффекта


# ============================================================
# УТИЛИТЫ
# ============================================================

def db_to_linear(db: float) -> float:
    """Конвертация децибел в линейное значение."""
    return 10.0 ** (db / 20.0)


def linear_to_db(linear: float) -> float:
    """Конвертация линейного значения в децибелы."""
    if linear <= 0:
        return -np.inf
    return 20.0 * np.log10(linear)


def generate_random_params() -> dict:
    """
    Генерирует случайные параметры для всех трансформаций.
    Каждый вызов даёт уникальный набор настроек.
    """
    params = {
        # Питч шифтинг
        'pitch_cents': random.uniform(PITCH_SHIFT_CENTS_MIN, PITCH_SHIFT_CENTS_MAX),

        # Темп
        'tempo_rate': random.uniform(TEMPO_CHANGE_MIN, TEMPO_CHANGE_MAX),

        # EQ
        'low_cut_db': random.uniform(LOW_CUT_GAIN_DB * 1.5, LOW_CUT_GAIN_DB * 0.5),
        'high_cut_db': random.uniform(HIGH_CUT_GAIN_DB * 1.5, HIGH_CUT_GAIN_DB * 0.5),
        'mid_boost_db': random.uniform(MID_BOOST_GAIN_DB * 0.5, MID_BOOST_GAIN_DB * 1.5),
        'mid_freq': random.uniform(800, 2000),

        # Chorus/Flanger
        'chorus_enabled': random.choice([True, True, False]),  # 66% вероятность
        'chorus_rate': random.uniform(CHORUS_RATE_MIN, CHORUS_RATE_MAX),
        'chorus_depth': random.uniform(CHORUS_DEPTH_MIN, CHORUS_DEPTH_MAX),
        'chorus_mix': random.uniform(CHORUS_MIX_MIN, CHORUS_MIX_MAX),

        # Шум
        'noise_level_db': random.uniform(NOISE_LEVEL_DB_MIN, NOISE_LEVEL_DB_MAX),
        'noise_type': random.choice(['white', 'pink', 'vinyl']),

        # Reverb/Delay
        'reverb_enabled': random.choice([True, True, False]),
        'reverb_decay': random.uniform(REVERB_DECAY_MIN, REVERB_DECAY_MAX),
        'reverb_damping': random.uniform(0.3, 0.7),
        'delay_enabled': random.choice([True, False]),
        'delay_ms': random.uniform(DELAY_MS_MIN, DELAY_MS_MAX),
        'delay_gain': random.uniform(0.1, 0.3),
        'delay_channel': random.choice(['left', 'right', 'both']),

        # Padding
        'pad_start': random.uniform(PAD_SILENCE_MIN, PAD_SILENCE_MAX),
        'pad_end': random.uniform(0.05, 0.2),

        # Стерео обработка
        'stereo_width': random.uniform(0.9, 1.2),
    }

    return params


def print_params(params: dict):
    """Выводит применённые параметры в читаемом виде."""
    print("\n" + "=" * 60)
    print("  ПРИМЕНЁННЫЕ ПАРАМЕТРЫ УНИКАЛИЗАЦИИ")
    print("=" * 60)
    print(f"  🎵 Питч шифтинг:     {params['pitch_cents']:+.1f} центов")
    print(f"  ⏱  Изменение темпа:   {(params['tempo_rate'] - 1) * 100:+.1f}%")
    print(f"  🎛  EQ низкие:        {params['low_cut_db']:.1f} dB @ <{LOW_CUT_FREQ} Гц")
    print(f"  🎛  EQ высокие:       {params['high_cut_db']:.1f} dB @ >{HIGH_CUT_FREQ} Гц")
    print(f"  🎛  EQ средние:       {params['mid_boost_db']:+.1f} dB @ {params['mid_freq']:.0f} Гц")

    if params['chorus_enabled']:
        print(f"  🌊 Chorus:           rate={params['chorus_rate']:.2f} Гц, "
              f"depth={params['chorus_depth']*1000:.1f} мс, mix={params['chorus_mix']*100:.0f}%")
    else:
        print(f"  🌊 Chorus:           выключен")

    print(f"  🔊 Шум:             {params['noise_level_db']:.1f} dB ({params['noise_type']})")

    if params['reverb_enabled']:
        print(f"  🏛  Reverb:           decay={params['reverb_decay']:.2f} сек, "
              f"damping={params['reverb_damping']:.2f}")
    else:
        print(f"  🏛  Reverb:           выключен")

    if params['delay_enabled']:
        print(f"  📡 Delay:            {params['delay_ms']:.1f} мс, "
              f"gain={params['delay_gain']:.2f}, канал={params['delay_channel']}")
    else:
        print(f"  📡 Delay:            выключен")

    print(f"  🔇 Padding начало:   {params['pad_start']:.2f} сек")
    print(f"  🔇 Padding конец:    {params['pad_end']:.2f} сек")
    print(f"  📐 Стерео ширина:    {params['stereo_width']:.2f}")
    print("=" * 60 + "\n")


# ============================================================
# DSP МОДУЛИ
# ============================================================

def apply_pitch_shift(audio: np.ndarray, sr: int, cents: float) -> np.ndarray:
    """
    Микро-питч шифтинг с использованием librosa.
    Сдвигает тональность на указанное количество центов,
    не изменяя длительность.

    Args:
        audio: аудиоданные (моно или стерео)
        sr: sample rate
        cents: сдвиг в центах (-50..+50)

    Returns:
        Обработанный массив
    """
    if abs(cents) < 1.0:
        # Слишком малый сдвиг — пропускаем
        return audio

    n_steps = cents / 100.0  # конвертируем центы в полутона

    if audio.ndim == 1:
        # Моно
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
    else:
        # Стерео — обрабатываем каждый канал отдельно
        result = np.zeros_like(audio)
        for ch in range(audio.shape[0]):
            result[ch] = librosa.effects.pitch_shift(audio[ch], sr=sr, n_steps=n_steps)
        return result


def apply_time_stretch(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """
    Изменение темпа с помощью Phase Vocoder.
    Сохраняет тональность, изменяет скорость.

    Args:
        audio: аудиоданные
        sr: sample rate
        rate: коэффициент скорости (0.93..1.07)

    Returns:
        Обработанный массив
    """
    if abs(rate - 1.0) < 0.005:
        return audio

    if audio.ndim == 1:
        return librosa.effects.time_stretch(audio, rate=rate)
    else:
        result = np.zeros_like(audio)
        for ch in range(audio.shape[0]):
            stretched = librosa.effects.time_stretch(audio[ch], rate=rate)
            result[ch] = stretched
        # Выравниваем длины каналов
        min_len = min(result.shape[1], audio.shape[1])
        return result[:, :min_len] if result.shape[1] > min_len else result


def apply_eq(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Применение параметрического эквалайзера.
    - Подавление суб-басов (<60 Гц)
    - Подавление ультравысоких (>15 кГц)
    - Буст в середине (shelf)

    Использует каскад biquad-фильтров (SOS form).

    Args:
        audio: аудиоданные
        sr: sample rate
        params: словарь с параметрами EQ

    Returns:
        Обработанный массив
    """
    nyquist = sr / 2.0
    result = audio.copy()

    # 1. High-pass фильтр для подавления суб-басов
    # Используем 2-й порядок Butterworth
    low_freq_norm = min(LOW_CUT_FREQ / nyquist, 0.99)
    sos_hp = butter(2, low_freq_norm, btype='high', output='sos')

    # 2. Low-pass фильтр для подавления ультравысоких
    high_freq_norm = min(HIGH_CUT_FREQ / nyquist, 0.99)
    sos_lp = butter(2, high_freq_norm, btype='low', output='sos')

    # 3. Peaking EQ для средних частот (biquad peaking filter)
    mid_freq = params['mid_freq']
    mid_gain = params['mid_boost_db']
    Q = 1.5  # добротность

    # Применяем фильтры
    if result.ndim == 1:
        # High-pass (с учётом усиления)
        gain_hp = db_to_linear(params['low_cut_db'])
        # Комбинируем: лёгкое подавление через shelving
        result = _apply_shelf_filter(result, sr, LOW_CUT_FREQ * 2, params['low_cut_db'], 'low')
        result = _apply_shelf_filter(result, sr, HIGH_CUT_FREQ / 2, params['high_cut_db'], 'high')
        result = _apply_peaking_eq(result, sr, mid_freq, mid_gain, Q)
    else:
        for ch in range(result.shape[0]):
            result[ch] = _apply_shelf_filter(result[ch], sr, LOW_CUT_FREQ * 2, params['low_cut_db'], 'low')
            result[ch] = _apply_shelf_filter(result[ch], sr, HIGH_CUT_FREQ / 2, params['high_cut_db'], 'high')
            result[ch] = _apply_peaking_eq(result[ch], sr, mid_freq, mid_gain, Q)

    return result


def _apply_shelf_filter(audio: np.ndarray, sr: int, freq: float, gain_db: float,
                         shelf_type: str) -> np.ndarray:
    """
    Low-shelf или High-shelf фильтр.
    Реализация через biquad coefficients.
    """
    nyquist = sr / 2.0
    w0 = 2 * np.pi * freq / sr
    A = 10.0 ** (gain_db / 40.0)  # sqrt of linear gain
    alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)  # Q = sqrt(2)/2 for shelf

    if shelf_type == 'low':
        # Low shelf filter coefficients
        b0 = A * ((A + 1) - (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * np.cos(w0))
        b2 = A * ((A + 1) - (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) + (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha
        a1 = -2 * ((A - 1) + (A + 1) * np.cos(w0))
        a2 = (A + 1) + (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha
    else:
        # High shelf filter coefficients
        b0 = A * ((A + 1) + (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * np.cos(w0))
        b2 = A * ((A + 1) + (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) - (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha
        a1 = 2 * ((A - 1) - (A + 1) * np.cos(w0))
        a2 = (A + 1) - (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha

    # Нормализация
    b = np.array([b0/a0, b1/a0, b2/a0])
    a = np.array([1.0, a1/a0, a2/a0])

    return lfilter(b, a, audio)


def _apply_peaking_eq(audio: np.ndarray, sr: int, freq: float,
                       gain_db: float, Q: float) -> np.ndarray:
    """
    Peaking EQ фильтр (bell filter).
    Усиливает или подавляет полосу вокруг центральной частоты.
    """
    w0 = 2 * np.pi * freq / sr
    A = 10.0 ** (gain_db / 40.0)
    alpha = np.sin(w0) / (2.0 * Q)

    b0 = 1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / A

    b = np.array([b0/a0, b1/a0, b2/a0])
    a = np.array([1.0, a1/a0, a2/a0])

    return lfilter(b, a, audio)


def apply_chorus(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Эффект Chorus/Flanger через модулированную линию задержки.
    Создаёт эффект "размывания" спектральных пиков.

    Args:
        audio: аудиоданные
        sr: sample rate
        params: параметры chorus (rate, depth, mix)

    Returns:
        Обработанный массив
    """
    if not params['chorus_enabled']:
        return audio

    rate = params['chorus_rate']      # частота LFO (Гц)
    depth = params['chorus_depth']    # глубина модуляции (сек)
    mix = params['chorus_mix']        # wet/dry mix

    # Базовая задержка (центр модуляции)
    base_delay = 0.007  # 7 мс — типично для chorus
    max_delay_samples = int((base_delay + depth) * sr) + 2

    if audio.ndim == 1:
        return _chorus_mono(audio, sr, rate, depth, base_delay, max_delay_samples, mix)
    else:
        result = np.zeros_like(audio)
        for ch in range(audio.shape[0]):
            # Разная фаза LFO для каждого канала для стерео-эффекта
            phase_offset = ch * np.pi / 3.0
            result[ch] = _chorus_mono(audio[ch], sr, rate, depth, base_delay,
                                       max_delay_samples, mix, phase_offset)
        return result


def _chorus_mono(audio: np.ndarray, sr: int, rate: float, depth: float,
                  base_delay: float, max_delay_samples: int, mix: float,
                  phase_offset: float = 0.0) -> np.ndarray:
    """Chorus для одного канала с интерполяцией задержки."""
    n_samples = len(audio)
    output = np.zeros(n_samples)

    # LFO (синусоидальная модуляция)
    t = np.arange(n_samples) / sr
    lfo = np.sin(2 * np.pi * rate * t + phase_offset)

    # Модулированная задержка в сэмплах
    delay_samples = (base_delay + depth * lfo) * sr
    delay_samples = np.clip(delay_samples, 1, max_delay_samples - 1)

    # Буфер задержки
    buffer = np.zeros(max_delay_samples)

    for i in range(n_samples):
        buffer[i % max_delay_samples] = audio[i]

        # Целая и дробная часть задержки (линейная интерполяция)
        read_pos = i - delay_samples[i]
        if read_pos < 0:
            read_pos += max_delay_samples

        idx_int = int(read_pos) % max_delay_samples
        idx_frac = read_pos - int(read_pos)

        # Линейная интерполяция
        idx_next = (idx_int + 1) % max_delay_samples
        delayed = buffer[idx_int] * (1 - idx_frac) + buffer[idx_next] * idx_frac

        output[i] = audio[i] * (1 - mix) + delayed * mix

    return output


def generate_noise(n_samples: int, sr: int, noise_type: str) -> np.ndarray:
    """
    Генерация шума различного типа.

    Args:
        n_samples: количество сэмплов
        sr: sample rate
        noise_type: 'white', 'pink', или 'vinyl'

    Returns:
        Массив шума с амплитудой в диапазоне [-1, 1]
    """
    if noise_type == 'white':
        # Белый шум — равномерный спектр
        noise = np.random.randn(n_samples)

    elif noise_type == 'pink':
        # Розовый шум — спад 3 дБ/октаву (1/f шум)
        # Метод Voss-McCartney (упрощённый)
        white = np.random.randn(n_samples)
        # Применяем фильтр 1/f через FFT
        fft_white = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0/sr)
        freqs[0] = 1.0  # избегаем деления на ноль
        # Спектр розового шума: 1/sqrt(f)
        pink_filter = 1.0 / np.sqrt(freqs)
        pink_filter[0] = 0  # убираем DC компоненту
        fft_pink = fft_white * pink_filter
        noise = np.fft.irfft(fft_pink, n=n_samples)

    elif noise_type == 'vinyl':
        # Виниловый треск — случайные импульсы + розовый шум
        # Базовый розовый шум
        base_noise = generate_noise(n_samples, sr, 'pink') * 0.3

        # Добавляем случайные "щелчки" (crackle)
        n_clicks = int(n_samples / sr * random.uniform(2, 8))  # 2-8 щелчков в секунду
        click_positions = np.random.randint(0, n_samples, n_clicks)
        for pos in click_positions:
            click_len = random.randint(int(sr * 0.0005), int(sr * 0.003))
            click = np.random.randn(click_len) * random.uniform(0.3, 1.0)
            end_pos = min(pos + click_len, n_samples)
            base_noise[pos:end_pos] += click[:end_pos - pos]

        noise = base_noise

    else:
        noise = np.random.randn(n_samples)

    # Нормализация в [-1, 1]
    max_val = np.max(np.abs(noise))
    if max_val > 0:
        noise = noise / max_val

    return noise


def apply_noise(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Добавление шумового фона к аудио.
    Уровень шума очень низкий (-40...-50 dB), но меняет
    цифровую сигнатуру файла.

    Args:
        audio: аудиоданные
        sr: sample rate
        params: параметры шума

    Returns:
        Аудио с добавленным шумом
    """
    noise_level = db_to_linear(params['noise_level_db'])

    if audio.ndim == 1:
        n_samples = len(audio)
        noise = generate_noise(n_samples, sr, params['noise_type'])
        result = audio + noise * noise_level
    else:
        n_samples = audio.shape[1]
        result = audio.copy()
        for ch in range(audio.shape[0]):
            noise = generate_noise(n_samples, sr, params['noise_type'])
            result[ch] = audio[ch] + noise * noise_level

    return result


def generate_reverb_ir(sr: int, decay_time: float, damping: float) -> np.ndarray:
    """
    Генерация импульсного отклика (IR) для реверберации.
    Использует экспоненциально затухающий белый шум.

    Args:
        sr: sample rate
        decay_time: время затухания (сек)
        damping: коэффициент демпфирования (0-1)

    Returns:
        Impulse Response массив
    """
    ir_length = int(sr * decay_time)
    t = np.arange(ir_length) / sr

    # Экспоненциальное затухание
    decay_curve = np.exp(-3.0 * t / decay_time)

    # Демпфирование высоких частот (имитация поглощения)
    # Применяем low-pass через скользящее среднее
    noise = np.random.randn(ir_length)

    # Простое демпфирование — сглаживание
    damp_window = max(1, int(sr * damping * 0.001))  # 0-1 мс сглаживание
    if damp_window > 1:
        kernel = np.ones(damp_window) / damp_window
        noise = np.convolve(noise, kernel, mode='same')

    # Комбинируем
    ir = noise * decay_curve

    # Нормализация
    ir[0] = 1.0  # прямой сигнал
    max_val = np.max(np.abs(ir))
    if max_val > 0:
        ir = ir / max_val

    return ir


def apply_reverb(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Добавление реверберации через свёртку с синтетическим IR.

    Args:
        audio: аудиоданные
        sr: sample rate
        params: параметры реверба

    Returns:
        Обработанный массив
    """
    if not params['reverb_enabled']:
        return audio

    decay = params['reverb_decay']
    damping = params['reverb_damping']
    wet_mix = 0.15  # доля wet сигнала (не слишком много)

    ir = generate_reverb_ir(sr, decay, damping)

    if audio.ndim == 1:
        wet = np.convolve(audio, ir, mode='full')[:len(audio)]
        result = audio * (1 - wet_mix) + wet * wet_mix
    else:
        result = np.zeros_like(audio)
        for ch in range(audio.shape[0]):
            # Разные IR для каждого канала
            ir_ch = generate_reverb_ir(sr, decay * (1 + ch * 0.1), damping)
            wet = np.convolve(audio[ch], ir_ch, mode='full')[:len(audio[ch])]
            result[ch] = audio[ch] * (1 - wet_mix) + wet * wet_mix

    return result


def apply_delay(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Добавление микро-задержки (slapback delay) на один канал.
    Создаёт стерео-эффект и меняет временную структуру.

    Args:
        audio: аудиоданные
        sr: sample rate
        params: параметры задержки

    Returns:
        Обработанный массив
    """
    if not params['delay_enabled']:
        return audio

    delay_samples = int(params['delay_ms'] * sr / 1000.0)
    gain = params['delay_gain']
    target_channel = params['delay_channel']

    if audio.ndim == 1:
        # Моно -> Стерео с задержкой на один канал
        result = np.zeros((2, len(audio)))
        result[0] = audio.copy()
        result[1] = audio.copy()

        # Добавляем задержку
        delayed = np.zeros_like(audio)
        delayed[delay_samples:] = audio[:-delay_samples] * gain

        if target_channel == 'left':
            result[0] += delayed
        elif target_channel == 'right':
            result[1] += delayed
        else:  # both
            result[0] += delayed
            delayed2 = np.zeros_like(audio)
            delayed2[delay_samples + int(delay_samples * 0.3):] = \
                audio[:-delay_samples - int(delay_samples * 0.3)] * gain * 0.7
            result[1] += delayed2

        return result
    else:
        # Уже стерео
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
    """
    Модификация ширины стерео-образа.
    Усиливает разницу между каналами.

    Args:
        audio: стерео аудиоданные (2, N)
        params: параметры (stereo_width)

    Returns:
        Обработанный массив
    """
    if audio.ndim == 1:
        return audio

    width = params['stereo_width']

    # Mid/Side обработка
    mid = (audio[0] + audio[1]) / 2.0
    side = (audio[0] - audio[1]) / 2.0

    # Усиливаем side-сигнал
    side *= width

    # Обратное преобразование
    result = np.zeros_like(audio)
    result[0] = mid + side
    result[1] = mid - side

    return result


def trim_and_pad(audio: np.ndarray, sr: int, params: dict) -> np.ndarray:
    """
    Обрезка тишины и добавление padding.
    - Удаляет тишину в начале и конце
    - Добавляет случайную паузу перед первым звуком

    Args:
        audio: аудиоданные
        sr: sample rate
        params: параметры padding

    Returns:
        Обработанный массив
    """
    pad_start_samples = int(params['pad_start'] * sr)
    pad_end_samples = int(params['pad_end'] * sr)

    # Порог для определения тишины
    threshold = 0.01

    if audio.ndim == 1:
        # Находим начало и конец звука
        abs_audio = np.abs(audio)

        # Начало: первый сэмпл выше порога
        start_idx = 0
        for i in range(len(abs_audio)):
            if abs_audio[i] > threshold:
                start_idx = max(0, i - int(sr * 0.01))  # 10 мс запаса
                break

        # Конец: последний сэмпл выше порога
        end_idx = len(audio)
        for i in range(len(abs_audio) - 1, -1, -1):
            if abs_audio[i] > threshold:
                end_idx = min(len(audio), i + int(sr * 0.01))
                break

        # Обрезаем
        trimmed = audio[start_idx:end_idx]

        # Добавляем padding
        pad_start = np.zeros(pad_start_samples)
        pad_end = np.zeros(pad_end_samples)
        result = np.concatenate([pad_start, trimmed, pad_end])

    else:
        # Стерео — находим по максимуму из всех каналов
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

        # Padding
        pad_start = np.zeros((audio.shape[0], pad_start_samples))
        pad_end = np.zeros((audio.shape[0], pad_end_samples))
        result = np.concatenate([pad_start, trimmed, pad_end], axis=1)

    return result


def normalize_audio(audio: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """
    Нормализация громкости до целевого уровня.
    Предотвращает клиппинг и выравнивает громкость.

    Args:
        audio: аудиоданные
        target_db: целевой уровень в dB (по умолчанию -1 dB)

    Returns:
        Нормализованный массив
    """
    target_linear = db_to_linear(target_db)

    if audio.ndim == 1:
        peak = np.max(np.abs(audio))
    else:
        peak = np.max(np.abs(audio))

    if peak > 0:
        gain = target_linear / peak
        # Ограничиваем усиление чтобы не было клиппинга
        gain = min(gain, 1.0 / peak) if peak > target_linear else gain
        audio = audio * gain

    # Финальный clip-safe limiter
    audio = np.clip(audio, -1.0, 1.0)

    return audio


# ============================================================
# ОСНОВНАЯ ФУНКЦИЯ ОБРАБОТКИ
# ============================================================

def load_audio(input_path: str) -> Tuple[np.ndarray, int]:
    """
    Загрузка аудиофайла с поддержкой различных форматов.

    Поддерживаемые форматы: WAV, FLAC, OGG, MP3 (через pydub+ffmpeg)

    Args:
        input_path: путь к входному файлу

    Returns:
        Кортеж (audio_data, sample_rate)
        audio_data: numpy array, shape (channels, samples) или (samples,) для моно
        sample_rate: int
    """
    ext = os.path.splitext(input_path)[1].lower()

    if ext in ['.wav', '.flac', '.ogg']:
        # Прямая загрузка через soundfile
        audio, sr = sf.read(input_path, always_2d=False)
        # soundfile возвращает (samples,) или (samples, channels)
        if audio.ndim == 2:
            audio = audio.T  # конвертируем в (channels, samples)
        return audio, sr

    elif ext == '.mp3':
        if not PYDUB_AVAILABLE:
            raise ValueError("Для загрузки MP3 необходим pydub: pip install pydub")

        # Загрузка MP3 через pydub
        audio_seg = AudioSegment.from_mp3(input_path)
        sr = audio_seg.frame_rate
        channels = audio_seg.channels
        samples = np.array(audio_seg.get_array_of_samples(), dtype=np.float32)

        # Нормализация в диапазон [-1, 1]
        bit_depth = audio_seg.sample_width * 8
        max_val = 2 ** (bit_depth - 1)
        samples = samples / max_val

        if channels == 2:
            # Интерлиaved -> раздельные каналы
            left = samples[0::2]
            right = samples[1::2]
            audio = np.stack([left, right])
        else:
            audio = samples

        return audio, sr

    elif ext in ['.m4a', '.aac', '.wma', '.opus']:
        if not PYDUB_AVAILABLE:
            raise ValueError(f"Для загрузки {ext} необходим pydub: pip install pydub")

        audio_seg = AudioSegment.from_file(input_path)
        sr = audio_seg.frame_rate
        channels = audio_seg.channels
        samples = np.array(audio_seg.get_array_of_samples(), dtype=np.float32)

        bit_depth = audio_seg.sample_width * 8
        max_val = 2 ** (bit_depth - 1)
        samples = samples / max_val

        if channels == 2:
            left = samples[0::2]
            right = samples[1::2]
            audio = np.stack([left, right])
        else:
            audio = samples

        return audio, sr

    else:
        raise ValueError(f"Неподдерживаемый формат файла: {ext}")


def save_audio(audio: np.ndarray, sr: int, output_path: str, format: str = None):
    """
    Сохранение аудио в файл.

    Args:
        audio: аудиоданные
        sr: sample rate
        output_path: путь к выходному файлу
        format: формат (определяется по расширению если не указан)
    """
    ext = os.path.splitext(output_path)[1].lower()

    if ext in ['.wav', '.flac', '.ogg']:
        # Сохраняем через soundfile
        if audio.ndim == 2:
            # (channels, samples) -> (samples, channels)
            audio_out = audio.T
        else:
            audio_out = audio

        sf.write(output_path, audio_out, sr)

    elif ext == '.mp3':
        if not PYDUB_AVAILABLE:
            # Fallback: сохраняем как WAV
            wav_path = output_path.replace('.mp3', '.wav')
            print(f"Предупреждение: pydub не установлен. Сохраняю как WAV: {wav_path}")
            if audio.ndim == 2:
                audio_out = audio.T
            else:
                audio_out = audio
            sf.write(wav_path, audio_out, sr)
            return

        # Конвертируем в AudioSegment
        if audio.ndim == 2:
            # Стерео
            left = (audio[0] * 32767).astype(np.int16)
            right = (audio[1] * 32767).astype(np.int16)
            # Интерлиивинг
            interleaved = np.empty(len(left) + len(right), dtype=np.int16)
            interleaved[0::2] = left
            interleaved[1::2] = right
            audio_seg = AudioSegment(
                data=interleaved.tobytes(),
                sample_width=2,
                frame_rate=sr,
                channels=2
            )
        else:
            samples = (audio * 32767).astype(np.int16)
            audio_seg = AudioSegment(
                data=samples.tobytes(),
                sample_width=2,
                frame_rate=sr,
                channels=1
            )

        audio_seg.export(output_path, format='mp3', bitrate='320k')

    else:
        # Fallback — WAV
        if audio.ndim == 2:
            audio_out = audio.T
        else:
            audio_out = audio
        sf.write(output_path, audio_out, sr)


def process_audio(input_path: str, output_path: str,
                  params: dict = None, verbose: bool = True) -> dict:
    """
    Основная функция обработки аудио.
    Применяет все трансформации в определённом порядке.

    Порядок обработки (важен для качества):
    1. Загрузка аудио
    2. Time stretching (изменение темпа)
    3. Pitch shifting (изменение тональности)
    4. EQ (эквалайзер)
    5. Chorus/Flanger (спектральная маскировка)
    6. Noise injection (шумовой фон)
    7. Reverb (реверберация)
    8. Delay (задержка)
    9. Stereo width (ширина стерео)
    10. Trim & Pad (обрезка + паузы)
    11. Normalize (нормализация)
    12. Сохранение

    Args:
        input_path: путь к входному файлу
        output_path: путь к выходному файлу
        params: словарь параметров (если None — генерируются случайно)
        verbose: выводить ли информацию о процессе

    Returns:
        Словарь с применёнными параметрами
    """
    start_time = time.time()

    # Генерируем параметры если не заданы
    if params is None:
        params = generate_random_params()

    if verbose:
        print(f"\n🎧 Аудио Уникализатор v1.0")
        print(f"   Вход:  {input_path}")
        print(f"   Выход: {output_path}")
        print_params(params)

    # Шаг 1: Загрузка
    if verbose:
        print("📂 Загрузка аудиофайла...", end=" ", flush=True)
    audio, sr = load_audio(input_path)
    original_duration = len(audio) / sr if audio.ndim == 1 else audio.shape[1] / sr
    if verbose:
        channels = 1 if audio.ndim == 1 else audio.shape[0]
        print(f"✓ ({original_duration:.1f}с, {channels}ch, {sr} Гц)")

    # Шаг 2: Time Stretching
    if verbose:
        print("⏱  Time stretching...", end=" ", flush=True)
    audio = apply_time_stretch(audio, sr, params['tempo_rate'])
    if verbose:
        print(f"✓ (rate={params['tempo_rate']:.3f})")

    # Шаг 3: Pitch Shifting
    if verbose:
        print("🎵 Pitch shifting...", end=" ", flush=True)
    audio = apply_pitch_shift(audio, sr, params['pitch_cents'])
    if verbose:
        print(f"✓ ({params['pitch_cents']:+.1f} cents)")

    # Шаг 4: EQ
    if verbose:
        print("🎛  Эквалайзер...", end=" ", flush=True)
    audio = apply_eq(audio, sr, params)
    if verbose:
        print("✓")

    # Шаг 5: Chorus/Flanger
    if verbose:
        status = "enabled" if params['chorus_enabled'] else "disabled"
        print(f"🌊 Chorus ({status})...", end=" ", flush=True)
    audio = apply_chorus(audio, sr, params)
    if verbose:
        print("✓")

    # Шаг 6: Noise Injection
    if verbose:
        print(f"🔊 Noise injection ({params['noise_type']})...", end=" ", flush=True)
    audio = apply_noise(audio, sr, params)
    if verbose:
        print(f"✓ ({params['noise_level_db']:.1f} dB)")

    # Шаг 7: Reverb
    if verbose:
        status = "enabled" if params['reverb_enabled'] else "disabled"
        print(f"🏛  Reverb ({status})...", end=" ", flush=True)
    audio = apply_reverb(audio, sr, params)
    if verbose:
        print("✓")

    # Шаг 8: Delay
    if verbose:
        status = "enabled" if params['delay_enabled'] else "disabled"
        print(f"📡 Delay ({status})...", end=" ", flush=True)
    audio = apply_delay(audio, sr, params)
    if verbose:
        print("✓")

    # Шаг 9: Stereo Width
    if verbose:
        print("📐 Stereo width...", end=" ", flush=True)
    audio = apply_stereo_width(audio, params)
    if verbose:
        print(f"✓ (width={params['stereo_width']:.2f})")

    # Шаг 10: Trim & Pad
    if verbose:
        print("✂️  Trim & Pad...", end=" ", flush=True)
    audio = trim_and_pad(audio, sr, params)
    if verbose:
        print("✓")

    # Шаг 11: Normalize
    if verbose:
        print("📊 Normalization...", end=" ", flush=True)
    audio = normalize_audio(audio, target_db=-1.0)
    if verbose:
        print("✓")

    # Шаг 12: Сохранение
    if verbose:
        print("💾 Сохранение...", end=" ", flush=True)
    save_audio(audio, sr, output_path)
    if verbose:
        print("✓")

    # Итоговая информация
    elapsed = time.time() - start_time
    new_duration = len(audio) / sr if audio.ndim == 1 else audio.shape[1] / sr
    file_size = os.path.getsize(output_path) / (1024 * 1024)

    if verbose:
        print(f"\n✅ Готово! Время обработки: {elapsed:.1f} сек")
        print(f"   Длительность: {original_duration:.1f}с → {new_duration:.1f}с")
        print(f"   Размер файла: {file_size:.2f} МБ")
        print(f"   Уникальность: параметры сгенерированы случайно")
        print()

    return params


# ============================================================
# CLI ИНТЕРФЕЙС
# ============================================================

def main():
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(
        description='🎧 Аудио Уникализатор — изменение цифровой сигнатуры аудиофайла',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python audio_unique.py input.mp3 output.mp3
  python audio_unique.py input.wav output.flac --seed 42
  python audio_unique.py input.mp3 output.wav --pitch 25 --tempo 1.05
  python audio_unique.py input.flac output.mp3 --no-chorus --no-reverb
        """
    )

    parser.add_argument('input', help='Путь к входному аудиофайлу')
    parser.add_argument('output', help='Путь к выходному аудиофайлу')

    # Ручные параметры (переопределяют рандомизацию)
    parser.add_argument('--seed', type=int, default=None,
                        help='Seed для генератора случайных чисел (для воспроизводимости)')
    parser.add_argument('--pitch', type=float, default=None,
                        help=f'Питч шифтинг в центах ({PITCH_SHIFT_CENTS_MIN}..{PITCH_SHIFT_CENTS_MAX})')
    parser.add_argument('--tempo', type=float, default=None,
                        help=f'Коэффициент темпа ({TEMPO_CHANGE_MIN}..{TEMPO_CHANGE_MAX})')
    parser.add_argument('--noise-db', type=float, default=None,
                        help=f'Уровень шума в dB ({NOISE_LEVEL_DB_MIN}..{NOISE_LEVEL_DB_MAX})')
    parser.add_argument('--noise-type', choices=['white', 'pink', 'vinyl'], default=None,
                        help='Тип шума')
    parser.add_argument('--no-chorus', action='store_true', help='Отключить chorus')
    parser.add_argument('--no-reverb', action='store_true', help='Отключить reverb')
    parser.add_argument('--no-delay', action='store_true', help='Отключить delay')
    parser.add_argument('--quiet', '-q', action='store_true', help='Минимальный вывод')

    args = parser.parse_args()

    # Проверка входного файла
    if not os.path.exists(args.input):
        print(f"❌ Ошибка: Файл не найден: {args.input}")
        sys.exit(1)

    # Устанавливаем seed если задан
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    # Генерируем параметры
    params = generate_random_params()

    # Переопределяем ручными значениями
    if args.pitch is not None:
        params['pitch_cents'] = args.pitch
    if args.tempo is not None:
        params['tempo_rate'] = args.tempo
    if args.noise_db is not None:
        params['noise_level_db'] = args.noise_db
    if args.noise_type is not None:
        params['noise_type'] = args.noise_type
    if args.no_chorus:
        params['chorus_enabled'] = False
    if args.no_reverb:
        params['reverb_enabled'] = False
    if args.no_delay:
        params['delay_enabled'] = False

    verbose = not args.quiet

    try:
        process_audio(args.input, args.output, params=params, verbose=verbose)
    except Exception as e:
        print(f"\n❌ Ошибка обработки: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


# ============================================================
# ТОЧКА ВХОДА
# ============================================================

if __name__ == '__main__':
    main()
