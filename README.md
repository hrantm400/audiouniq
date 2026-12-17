<div align="center">

# Audio Unique (`audiouniq`)

**A local browser DSP studio and Python CLI for reshaping digital audio fingerprints while preserving clean musical playback.**

[![React](https://img.shields.io/badge/React-18-181A1F?style=flat-square&logo=react&logoColor=38C6B4)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-181A1F?style=flat-square&logo=typescript&logoColor=E5A93C)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6-181A1F?style=flat-square&logo=vite&logoColor=E5A93C)](https://vite.dev/)
[![Web Audio API](https://img.shields.io/badge/Web%20Audio%20API-Local%20DSP-181A1F?style=flat-square&logoColor=38C6B4)](#web-studio)
[![Python CLI](https://img.shields.io/badge/Python-3.9%2B-181A1F?style=flat-square&logo=python&logoColor=38C6B4)](#python-cli)
[![License: MIT](https://img.shields.io/badge/License-MIT-181A1F?style=flat-square)](LICENSE)

<br />

![Audio Unique DSP Studio Preview](docs/preview.png)

</div>

---

## Highlights

- **100% Local Processing** — In the Web Studio, files are decoded and processed directly in your browser using the Web Audio API. No uploads, no backend, no telemetry.
- **Vocal Remover (Instrumental Mode)** — Optional STFT Mid/Side vocal suppression (`Natural`, `Strong`, `Max`) that removes center-panned vocals while preserving sub-bass/kick (`< 140 Hz`) and stereo instrumentation. Includes a one-click **Music only** mode to extract a clean instrumental without altering tempo or pitch.
- **9-Stage Modular Signal Chain** — Toggle any DSP stage on or off individually directly from the rack.
- **3 Intensity Presets** — `Subtle`, `Balanced`, and `Strong` scale randomization ranges to match your target transparency vs. transformation depth.
- **Interactive Oscilloscope & Live A/B Monitoring** — Switch seamlessly between **A (Original)** and **B (Processed)** during playback, click anywhere on the waveform to seek, and visually compare timing/level shifts against the ghost trace.
- **Built-in Demo Synthesizer** — Click **Try Demo Track** to generate a 4-second stereo electric piano loop in memory and test the full chain immediately.
- **Dual Workflow** — Interactive browser studio (16-bit PCM `WAV` export) paired with a Python CLI (`audio_unique.py`) supporting batch terminal processing and `MP3 / FLAC / OGG / WAV` export via FFmpeg.

---

## DSP Pipeline

| # | Module | Engine (Web / CLI) | Role |
|---|---|---|---|
| `00` | **Vocal Remover** *(opt.)* | STFT Mid/Side (`2048-pt FFT`) | Strips center vocals (`160 Hz – 6 kHz`) while preserving bass (`< 140 Hz`) & stereo music |
| `01` | **Time Stretch** | WSOLA / Phase Vocoder (`librosa`) | Shifts tempo (±1.5–9%) without altering musical pitch |
| `02` | **Pitch Shift** | WSOLA + cubic Hermite resampling / `librosa` | Applies micro pitch shift (±10–70 cents) while preserving track duration |
| `03` | **Parametric EQ** | 3-band Biquad filters | Low-shelf cut, peaking mid-band boost, and high-shelf attenuation |
| `04` | **Stereo Chorus** | Modulated delay line with 90° L/R LFO offset | Subtle stereo spectral modulation |
| `05` | **Noise Floor** | White / Pink (Paul Kellet) / Vinyl crackle | Sub-threshold noise floor (−36 to −54 dB) |
| `06` | **FFT Reverb** | `OfflineAudioContext` + `ConvolverNode` / `fftconvolve` | Fast damped room ambience without blocking the UI thread |
| `07` | **Slapback Delay** | Left, right, or stereo micro-delay (10–35 ms) | Offsets early temporal reflections |
| `08` | **Stereo Width** | Mid/Side matrix | Fine-tunes stereo image width |
| `09` | **Trim, Pad & Norm** | Joint-channel trim/padding + −1.0 dBFS peak limiter | Shifts temporal markers and locks stereo-balanced output loudness |

---

## Quick Start

### Web Studio

Requires **Node.js 18+**:

```bash
git clone https://github.com/hrantm400/audiouniq.git
cd audiouniq
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

Build & verification commands:

```bash
npm run typecheck   # TypeScript type checking
npm run build       # Production bundle in dist/
npm run preview     # Preview production build
```

---

### Python CLI

For terminal workflows and direct `MP3` / `FLAC` / `OGG` export:

```bash
# Install FFmpeg (Ubuntu/Debian)
sudo apt install ffmpeg
# macOS: brew install ffmpeg

pip install -r requirements.txt
```

Usage examples:

```bash
# Full randomization (every run generates a fresh parameter set)
python audio_unique.py input.mp3 output.mp3

# Remove vocals (keep instrumental & bass) + reshape fingerprint
python audio_unique.py input.mp3 instrumental.mp3 --remove-vocals --vocal-strength 0.94

# Reproducible output with a fixed seed
python audio_unique.py input.mp3 output.mp3 --seed 42

# Manual parameter overrides
python audio_unique.py input.wav output.flac --pitch 30 --tempo 1.05 --no-chorus

# Vinyl noise texture without reverb or delay
python audio_unique.py input.mp3 output.mp3 --noise-type vinyl --noise-db -45 --no-reverb --no-delay
```

---

## Project Structure

```text
audiouniq/
├── src/
│   ├── App.tsx                  # Studio console, presets, live A/B player & DSP rack
│   ├── dsp-engine.ts            # WSOLA, Biquad EQ, FFT ConvolverNode Reverb & WAV encoder
│   ├── components/
│   │   └── WaveformDeck.tsx     # High-DPI canvas oscilloscope with A/B ghost trace & scrubbing
│   ├── index.css                # Studio color tokens & typography
│   └── main.tsx                 # React entry point
├── audio_unique.py              # Python CLI (librosa / scipy / pydub)
├── requirements.txt             # Python dependencies
├── docs/
│   └── preview.png              # Studio UI preview screenshot
├── index.html
├── vite.config.js
└── package.json
```

---

## Disclaimer

This project is intended for educational and research purposes in digital signal processing (DSP) and the Web Audio API. Always respect applicable copyright laws and platform terms of service.

## License

[MIT](LICENSE)
