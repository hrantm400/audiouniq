<div align="center">

# Audio Unique (`audiouniq`)

**Локальная DSP-студия в браузере и CLI-утилита на Python для изменения цифрового аудиоотпечатка (fingerprint) с сохранением качества звучания.**

[![React](https://img.shields.io/badge/React-18-181A1F?style=flat-square&logo=react&logoColor=38C6B4)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-181A1F?style=flat-square&logo=typescript&logoColor=E5A93C)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6-181A1F?style=flat-square&logo=vite&logoColor=E5A93C)](https://vite.dev/)
[![Web Audio API](https://img.shields.io/badge/Web%20Audio%20API-Local%20DSP-181A1F?style=flat-square&logoColor=38C6B4)](#web-студия)
[![Python CLI](https://img.shields.io/badge/Python-3.9%2B-181A1F?style=flat-square&logo=python&logoColor=38C6B4)](#python-cli)
[![License: MIT](https://img.shields.io/badge/License-MIT-181A1F?style=flat-square)](LICENSE)

<br />

![Audio Unique DSP Studio Preview](docs/preview.png)

</div>

---

## Возможности

- **100% локальная обработка** — в веб-версии аудиофайлы декодируются и обрабатываются прямо в браузере через Web Audio API, ничего не отправляется на внешние серверы.
- **9-ступенчатая DSP-цепь** — каждый модуль можно включить или отключить независимо прямо в стойке справа.
- **3 пресета интенсивности** — `Мягкий`, `Баланс` и `Сильный` масштабируют диапазоны рандомизации под задачу.
- **Интерактивный осциллограф и живое A/B-сравнение** — переключайтесь между **A (Оригинал)** и **B (Обработанный)** прямо во время воспроизведения, с фоновым силуэтом второго канала и перемоткой по клику на волну.
- **Встроенный демо-трек** — кнопка *«Попробовать демо-трек»* синтезирует 4-секундный стереосигнал в памяти для мгновенного теста без загрузки файла.
- **Два режима работы** — интерактивная веб-консоль (экспорт `16-bit PCM WAV`) и консольный Python-инструмент `audio_unique.py` с поддержкой `MP3 / FLAC / OGG / WAV` через FFmpeg.

---

## DSP-конвейер (9 модулей)

| # | Модуль | Технология (Web / CLI) | Назначение |
|---|---|---|---|
| `01` | **Time Stretch** | WSOLA / Phase Vocoder (`librosa`) | Сдвиг темпа (±1.5–9%) без искажения тональности |
| `02` | **Pitch Shift** | WSOLA + кубический ресемплинг / `librosa` | Микро-сдвиг высоты тона (±10–70 центов) при сохранении длительности |
| `03` | **Parametric EQ** | 3-полосные Biquad-фильтры | Low-shelf, peaking mid-boost и high-shelf коррекция спектра |
| `04` | **Stereo Chorus** | LFO с фазовым сдвигом 90° между L/R | Лёгкая спектральная модуляция |
| `05` | **Noise Floor** | White / Pink (Paul Kellet) / Vinyl | Субпороговый шумовой слой (−36…−54 dB) |
| `06` | **FFT Reverb** | `OfflineAudioContext` + `ConvolverNode` / IR-свёртка | Короткое пространственное окружение без подвисания UI |
| `07` | **Slapback Delay** | Одноканальный или стерео-дилэй (10–35 мс) | Сдвиг временных отражений |
| `08` | **Stereo Width** | Mid/Side матрица | Тонкая коррекция ширины стереобазы |
| `09` | **Trim, Pad & Norm** | Синхронный trim/pad по каналам + пик −1.0 dBFS | Сдвиг временных маркеров и ровная выходная громкость |

---

## Быстрый старт

### Web-студия

Требуется **Node.js 18+**:

```bash
git clone https://github.com/hrantm400/audiouniq.git
cd audiouniq
npm install
npm run dev
```

Откройте [http://localhost:3000](http://localhost:3000).

Команды для проверки и продакшен-сборки:

```bash
npm run typecheck   # Проверка типов TypeScript
npm run build       # Сборка в dist/
npm run preview     # Предпросмотр собранной версии
```

---

### Python CLI

Для пакетной работы в терминале и прямого экспорта в `MP3` / `FLAC` / `OGG`:

```bash
# Установите FFmpeg (Ubuntu/Debian)
sudo apt install ffmpeg
# macOS: brew install ffmpeg

pip install -r requirements.txt
```

Примеры запуска:

```bash
# Полная рандомизация (каждый запуск создаёт уникальные параметры)
python audio_unique.py input.mp3 output.mp3

# Воспроизводимый результат с фиксированным seed
python audio_unique.py input.mp3 output.mp3 --seed 42

# Ручная настройка параметров
python audio_unique.py input.wav output.flac --pitch 30 --tempo 1.05 --no-chorus

# Виниловый шум без реверберации и дилэя
python audio_unique.py input.mp3 output.mp3 --noise-type vinyl --noise-db -45 --no-reverb --no-delay
```

---

## Структура проекта

```text
audiouniq/
├── src/
│   ├── App.tsx                  # Студийная консоль, пресеты, A/B-плеер и рэк модулей
│   ├── dsp-engine.ts            # WSOLA, Biquad EQ, FFT ConvolverNode Reverb, WAV-кодер
│   ├── components/
│   │   └── WaveformDeck.tsx     # Canvas-осциллограф с силуэтом A/B и перемоткой
│   ├── index.css                # Студийная палитра и типографика
│   └── main.tsx                 # Точка входа React
├── audio_unique.py              # CLI-версия на Python (librosa / scipy / pydub)
├── requirements.txt             # Python-зависимости
├── docs/
│   └── preview.png              # Скриншот интерфейса
├── index.html
├── vite.config.js
└── package.json
```

---

## Дисклеймер

Проект создан в образовательных и исследовательских целях для изучения цифровой обработки сигналов (DSP) и Web Audio API. Соблюдайте законодательство об авторском праве и условия использования площадок.

## Лицензия

[MIT](LICENSE)
