import { useState, useRef, useCallback, useEffect, useMemo } from 'react';
import {
  Upload,
  Download,
  RotateCcw,
  AlertCircle,
  Loader2,
  AudioLines,
  Sparkles,
  RefreshCw,
  FileAudio,
  Check,
  ShieldCheck,
  Sliders,
  MicOff,
} from 'lucide-react';
import {
  generateRandomParams,
  processAudioBuffer,
  audioBufferToWav,
  computeWaveformPeaks,
  computeSignalMetrics,
  createDemoAudioBuffer,
  DEFAULT_MODULE_TOGGLES,
  PROCESSING_STEPS,
  type IntensityPreset,
  type VocalRemovalStrength,
  type ModuleToggles,
  type UniqueParams,
  type ProcessingProgress,
  type SignalMetrics,
} from './dsp-engine';
import { WaveformDeck } from './components/WaveformDeck';

interface FileInfo {
  name: string;
  size: number;
  duration: number;
  channels: number;
  sampleRate: number;
  isDemo?: boolean;
}

type AppState = 'idle' | 'loaded' | 'processing' | 'done' | 'error';

const PRESETS: { id: IntensityPreset; label: string; hint: string }[] = [
  { id: 'subtle', label: 'Subtle', hint: 'Minimal intervention, virtually transparent to the ear' },
  { id: 'balanced', label: 'Balanced', hint: 'Optimal fingerprint shift with clean playback quality' },
  { id: 'strong', label: 'Strong', hint: 'Deep spectral, timing, and spatial reshaping' },
];

const VOCAL_STRENGTHS: { id: VocalRemovalStrength; label: string }[] = [
  { id: 'natural', label: 'Natural' },
  { id: 'strong', label: 'Strong' },
  { id: 'max', label: 'Max' },
];

type DspRackToggleKey = Exclude<keyof ModuleToggles, 'vocalRemover'>;

interface ChainModuleDef {
  stepIndex: number;
  code: string;
  title: string;
  toggleKey: DspRackToggleKey;
  formatValue: (params: UniqueParams | null, enabled: boolean) => string;
}

const CHAIN_MODULES: ChainModuleDef[] = [
  {
    stepIndex: 2,
    code: '01',
    title: 'Time Stretch',
    toggleKey: 'timeStretch',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return 'WSOLA';
      const pct = (p.tempoRate - 1) * 100;
      return `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`;
    },
  },
  {
    stepIndex: 3,
    code: '02',
    title: 'Pitch Shift',
    toggleKey: 'pitchShift',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return '±50 ¢';
      return `${p.pitchCents >= 0 ? '+' : ''}${p.pitchCents.toFixed(1)} ¢`;
    },
  },
  {
    stepIndex: 4,
    code: '03',
    title: 'Parametric EQ',
    toggleKey: 'eq',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return '3-band';
      return `${p.lowCutDb.toFixed(1)} / +${p.midBoostDb.toFixed(1)} dB`;
    },
  },
  {
    stepIndex: 5,
    code: '04',
    title: 'Stereo Chorus',
    toggleKey: 'chorus',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return 'LFO 90°';
      return `${p.chorusRate.toFixed(1)} Hz · ${Math.round(p.chorusMix * 100)}%`;
    },
  },
  {
    stepIndex: 6,
    code: '05',
    title: 'Noise Floor',
    toggleKey: 'noise',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return '−45 dB';
      return `${p.noiseType} · ${p.noiseLevelDb.toFixed(0)} dB`;
    },
  },
  {
    stepIndex: 7,
    code: '06',
    title: 'FFT Reverb',
    toggleKey: 'reverb',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return 'Convolver';
      return `${p.reverbDecay.toFixed(2)} s`;
    },
  },
  {
    stepIndex: 8,
    code: '07',
    title: 'Slapback Delay',
    toggleKey: 'delay',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return '10–35 ms';
      const ch = p.delayChannel === 'both' ? 'L+R' : p.delayChannel === 'left' ? 'L' : 'R';
      return `${p.delayMs.toFixed(0)} ms · ${ch}`;
    },
  },
  {
    stepIndex: 8,
    code: '08',
    title: 'Stereo Width',
    toggleKey: 'stereoWidth',
    formatValue: (p, on) => {
      if (!on) return 'off';
      if (!p) return 'Mid/Side';
      return `${p.stereoWidth.toFixed(2)}×`;
    },
  },
  {
    stepIndex: 9,
    code: '09',
    title: 'Trim, Pad & Norm',
    toggleKey: 'trimPad',
    formatValue: (p, on) => {
      if (!on) return '−1.0 dBFS';
      if (!p) return '+pad · −1 dB';
      return `+${p.padStart.toFixed(2)}s · −1.0 dB`;
    },
  },
];

export default function App() {
  const [appState, setAppState] = useState<AppState>('idle');
  const [originalBuffer, setOriginalBuffer] = useState<AudioBuffer | null>(null);
  const [processedBuffer, setProcessedBuffer] = useState<AudioBuffer | null>(null);
  const [originalPeaks, setOriginalPeaks] = useState<Float32Array | null>(null);
  const [processedPeaks, setProcessedPeaks] = useState<Float32Array | null>(null);
  const [metrics, setMetrics] = useState<SignalMetrics | null>(null);
  const [params, setParams] = useState<UniqueParams | null>(null);
  const [progress, setProgress] = useState<ProcessingProgress | null>(null);
  const [fileInfo, setFileInfo] = useState<FileInfo | null>(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [dragOver, setDragOver] = useState(false);

  // Processing configuration
  const [preset, setPreset] = useState<IntensityPreset>('balanced');
  const [vocalStrength, setVocalStrength] = useState<VocalRemovalStrength>('strong');
  const [toggles, setToggles] = useState<ModuleToggles>(DEFAULT_MODULE_TOGGLES);

  // Live A/B player state
  const [activeTrack, setActiveTrack] = useState<'original' | 'processed'>('original');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  // Web Audio & playhead refs
  const fileInputRef = useRef<HTMLInputElement>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceRef = useRef<AudioBufferSourceNode | null>(null);
  const playStartCtxTimeRef = useRef(0);
  const playStartOffsetRef = useRef(0);
  const rafRef = useRef<number | null>(null);

  const activeBuffer =
    activeTrack === 'processed' && processedBuffer ? processedBuffer : originalBuffer;
  const activeDuration = activeBuffer?.duration ?? 0;

  const getAudioContext = useCallback(() => {
    if (!audioCtxRef.current) {
      audioCtxRef.current = new AudioContext();
    }
    return audioCtxRef.current;
  }, []);

  const stopRaf = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const stopPlayback = useCallback(
    (resetPosition: boolean = false) => {
      stopRaf();
      if (sourceRef.current) {
        sourceRef.current.onended = null;
        try {
          sourceRef.current.stop();
        } catch {
          // ignore already-stopped node
        }
        sourceRef.current = null;
      }
      setIsPlaying(false);
      if (resetPosition) {
        playStartOffsetRef.current = 0;
        setCurrentTime(0);
      }
    },
    [stopRaf]
  );

  const startPlayback = useCallback(
    async (buffer: AudioBuffer, offsetSeconds: number) => {
      stopPlayback(false);
      const ctx = getAudioContext();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const safeOffset = Math.max(0, Math.min(offsetSeconds, Math.max(0, buffer.duration - 0.02)));
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
      sourceRef.current = source;

      playStartCtxTimeRef.current = ctx.currentTime;
      playStartOffsetRef.current = safeOffset;
      setIsPlaying(true);

      source.onended = () => {
        if (sourceRef.current === source) {
          sourceRef.current = null;
          stopRaf();
          setIsPlaying(false);
          playStartOffsetRef.current = 0;
          setCurrentTime(0);
        }
      };

      const tick = () => {
        if (sourceRef.current !== source || !audioCtxRef.current) return;
        const elapsed = audioCtxRef.current.currentTime - playStartCtxTimeRef.current;
        const pos = Math.min(buffer.duration, playStartOffsetRef.current + elapsed);
        setCurrentTime(pos);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);

      source.start(0, safeOffset);
    },
    [getAudioContext, stopPlayback, stopRaf]
  );

  const handleTogglePlay = useCallback(() => {
    if (!activeBuffer) return;
    if (isPlaying) {
      if (audioCtxRef.current) {
        const elapsed = audioCtxRef.current.currentTime - playStartCtxTimeRef.current;
        const pos = Math.min(activeBuffer.duration, playStartOffsetRef.current + elapsed);
        playStartOffsetRef.current = pos;
        setCurrentTime(pos);
      }
      stopPlayback(false);
    } else {
      const startAt = currentTime >= activeBuffer.duration - 0.05 ? 0 : currentTime;
      void startPlayback(activeBuffer, startAt);
    }
  }, [activeBuffer, isPlaying, currentTime, stopPlayback, startPlayback]);

  const handleSeek = useCallback(
    (fraction: number) => {
      if (!activeBuffer) return;
      const nextTime = fraction * activeBuffer.duration;
      playStartOffsetRef.current = nextTime;
      setCurrentTime(nextTime);
      if (isPlaying) {
        void startPlayback(activeBuffer, nextTime);
      }
    },
    [activeBuffer, isPlaying, startPlayback]
  );

  // Seamless live A/B switching while preserving relative playback position
  const handleSelectTrack = useCallback(
    (track: 'original' | 'processed') => {
      if (track === activeTrack) return;
      const targetBuffer = track === 'processed' ? processedBuffer : originalBuffer;
      if (!targetBuffer) return;

      let pos = currentTime;
      if (isPlaying && audioCtxRef.current && activeBuffer) {
        const elapsed = audioCtxRef.current.currentTime - playStartCtxTimeRef.current;
        pos = Math.min(activeBuffer.duration, playStartOffsetRef.current + elapsed);
      }
      const relFrac = activeBuffer && activeBuffer.duration > 0 ? pos / activeBuffer.duration : 0;
      const mappedPos = Math.min(targetBuffer.duration - 0.02, Math.max(0, relFrac * targetBuffer.duration));

      setActiveTrack(track);
      playStartOffsetRef.current = mappedPos;
      setCurrentTime(mappedPos);

      if (isPlaying) {
        void startPlayback(targetBuffer, mappedPos);
      }
    },
    [activeTrack, processedBuffer, originalBuffer, currentTime, isPlaying, activeBuffer, startPlayback]
  );

  const loadDecodedBuffer = useCallback(
    (audioBuffer: AudioBuffer, info: FileInfo) => {
      stopPlayback(true);
      setOriginalBuffer(audioBuffer);
      setOriginalPeaks(computeWaveformPeaks(audioBuffer, 148));
      setProcessedBuffer(null);
      setProcessedPeaks(null);
      setMetrics(null);
      setParams(null);
      setActiveTrack('original');
      setFileInfo(info);
      setErrorMsg('');
      setAppState('loaded');
    },
    [stopPlayback]
  );

  // Load audio file from disk
  const handleFile = useCallback(
    async (file: File) => {
      try {
        stopPlayback(true);
        setErrorMsg('');

        const arrayBuffer = await file.arrayBuffer();
        const ctx = getAudioContext();
        if (ctx.state === 'suspended') {
          await ctx.resume().catch(() => {});
        }
        const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));

        loadDecodedBuffer(audioBuffer, {
          name: file.name,
          size: file.size,
          duration: audioBuffer.duration,
          channels: audioBuffer.numberOfChannels,
          sampleRate: audioBuffer.sampleRate,
        });
      } catch (err) {
        setErrorMsg(`Failed to decode "${file.name}": ${(err as Error).message}`);
        setAppState('error');
      }
    },
    [getAudioContext, loadDecodedBuffer, stopPlayback]
  );

  // Synthesize demo audio buffer
  const handleLoadDemo = useCallback(async () => {
    const ctx = getAudioContext();
    if (ctx.state === 'suspended') {
      await ctx.resume().catch(() => {});
    }
    const demo = createDemoAudioBuffer(ctx);
    const estSize = demo.length * demo.numberOfChannels * 2 + 44;
    loadDecodedBuffer(demo, {
      name: 'demo_rhodes_loop.wav',
      size: estSize,
      duration: demo.duration,
      channels: demo.numberOfChannels,
      sampleRate: demo.sampleRate,
      isDemo: true,
    });
  }, [getAudioContext, loadDecodedBuffer]);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      const file = e.dataTransfer.files[0];
      if (file) {
        void handleFile(file);
      }
    },
    [handleFile]
  );

  // Run DSP chain
  const handleProcess = useCallback(async () => {
    if (!originalBuffer) return;

    stopPlayback(true);
    const newParams = generateRandomParams(preset, toggles, vocalStrength);
    setParams(newParams);
    setAppState('processing');
    setProgress({ step: 1, totalSteps: PROCESSING_STEPS.length, stepName: 'Initializing...', percent: 0 });

    try {
      const result = await processAudioBuffer(originalBuffer, newParams, (p) => {
        setProgress(p);
      });
      setProcessedBuffer(result);
      setProcessedPeaks(computeWaveformPeaks(result, 148));
      setMetrics(computeSignalMetrics(originalBuffer, result));
      setActiveTrack('processed');
      setAppState('done');
    } catch (err) {
      setErrorMsg(`DSP processing failed: ${(err as Error).message}`);
      setAppState('error');
    }
  }, [originalBuffer, preset, toggles, vocalStrength, stopPlayback]);

  const handleDownload = useCallback(() => {
    if (!processedBuffer) return;
    const wavBlob = audioBufferToWav(processedBuffer);
    const url = URL.createObjectURL(wavBlob);
    const a = document.createElement('a');
    a.href = url;
    const baseName = fileInfo?.name?.replace(/\.[^.]+$/, '') || 'audio';
    const onlyVocals =
      params?.vocalRemovalEnabled &&
      !toggles.timeStretch &&
      !toggles.pitchShift &&
      !toggles.eq &&
      !toggles.chorus &&
      !toggles.noise &&
      !toggles.reverb &&
      !toggles.delay &&
      !toggles.stereoWidth &&
      !toggles.trimPad;
    const suffix = onlyVocals
      ? '_instrumental'
      : params?.vocalRemovalEnabled
        ? '_instrumental_unique'
        : '_unique';
    a.download = `${baseName}${suffix}.wav`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }, [processedBuffer, fileInfo, params, toggles]);

  const handleReset = useCallback(() => {
    stopPlayback(true);
    setOriginalBuffer(null);
    setProcessedBuffer(null);
    setOriginalPeaks(null);
    setProcessedPeaks(null);
    setMetrics(null);
    setParams(null);
    setFileInfo(null);
    setProgress(null);
    setActiveTrack('original');
    setErrorMsg('');
    setAppState('idle');
  }, [stopPlayback]);

  const toggleModule = useCallback((key: keyof ModuleToggles) => {
    setToggles((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const setInstrumentalOnlyMode = useCallback(() => {
    setToggles({
      vocalRemover: true,
      timeStretch: false,
      pitchShift: false,
      eq: false,
      chorus: false,
      noise: false,
      reverb: false,
      delay: false,
      stereoWidth: false,
      trimPad: false,
    });
  }, []);

  const enableAllDspModules = useCallback(() => {
    setToggles((prev) => ({
      ...DEFAULT_MODULE_TOGGLES,
      vocalRemover: prev.vocalRemover,
    }));
  }, []);

  useEffect(() => {
    return () => {
      stopPlayback(true);
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
      }
    };
  }, [stopPlayback]);

  const overallPercent = useMemo(() => {
    if (!progress) return 0;
    if (progress.step <= 0) return 0;
    return Math.min(
      100,
      Math.max(
        0,
        Math.round(((progress.step - 1) / progress.totalSteps) * 100 + progress.percent / progress.totalSteps)
      )
    );
  }, [progress]);

  const dspEnabledCount = useMemo(
    () => CHAIN_MODULES.filter((m) => toggles[m.toggleKey]).length,
    [toggles]
  );

  const anyActive = toggles.vocalRemover || dspEnabledCount > 0;
  const isInstrumentalOnly = toggles.vocalRemover && dspEnabledCount === 0;

  const activePresetInfo = PRESETS.find((p) => p.id === preset) ?? PRESETS[1];

  return (
    <div className="min-h-screen bg-[#111215] text-[#EFECE6] flex flex-col">
      {/* Hidden file input */}
      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,.mp3,.wav,.flac,.ogg,.m4a,.aac"
        className="hidden"
        onClick={(e) => e.stopPropagation()}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleFile(file);
          e.target.value = '';
        }}
      />

      {/* Studio Header */}
      <header className="border-b border-[#23262E] bg-[#14161B]/95 sticky top-0 z-20 backdrop-blur-sm">
        <div className="max-w-6xl mx-auto px-5 py-3.5 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-[#1E2128] border border-[#E5A93C]/40 flex items-center justify-center text-[#E5A93C]">
              <AudioLines size={18} />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-[#EFECE6]">Audio Unique</h1>
                <span className="font-mono-tech text-[10px] px-1.5 py-0.5 rounded bg-[#1E2128] border border-[#2D313C] text-[#989DA8]">
                  DSP v2.0
                </span>
              </div>
              <p className="text-xs text-[#8C919D]">Local Audio Fingerprint Studio</p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#181A1F] border border-[#272B34] text-[11px] text-[#989DA8]">
              <ShieldCheck size={13} className="text-[#38C6B4]" />
              <span>100% local in browser</span>
            </div>
            <a
              href="https://github.com/hrantm400/audiouniq"
              target="_blank"
              rel="noreferrer"
              className="px-2.5 py-1 rounded-md bg-[#181A1F] hover:bg-[#22252D] border border-[#272B34] font-mono-tech text-[11px] text-[#989DA8] hover:text-[#EFECE6] transition-colors"
            >
              GitHub
            </a>
          </div>
        </div>
      </header>

      {/* Main Studio Console */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-5 py-4">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* LEFT: PRIMARY DECK & OSCILLOSCOPE */}
          <section className="lg:col-span-7 xl:col-span-8 space-y-4">
            <div className="chassis-panel rounded-2xl p-5 space-y-5">
              {/* IDLE: Upload Bay */}
              {appState === 'idle' && (
                <div
                  role="button"
                  tabIndex={0}
                  onDragEnter={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  className={`rounded-xl border-2 border-dashed transition-colors cursor-pointer overflow-hidden ${
                    dragOver
                      ? 'border-[#E5A93C] bg-[#E5A93C]/[0.06]'
                      : 'border-[#2D313C] hover:border-[#464B59] bg-[#0C0D10]'
                  }`}
                >
                  <div className="studio-grid px-6 py-12 text-center space-y-6">
                    <div className="mx-auto w-14 h-14 rounded-xl bg-[#181A1F] border border-[#2E323D] flex items-center justify-center text-[#E5A93C]">
                      <Upload size={24} />
                    </div>

                    <div className="space-y-1.5 max-w-md mx-auto">
                      <h2 className="text-xl font-semibold text-[#EFECE6] tracking-tight">
                        Drop an audio track into the deck
                      </h2>
                      <p className="text-sm text-[#8C919D]">
                        Reshapes the digital acoustic fingerprint via WSOLA, parametric EQ, stereo chorus, and FFT reverb — entirely on your device.
                      </p>
                      <p className="font-mono-tech text-[11px] text-[#626774] pt-1">
                        MP3 · WAV · FLAC · OGG · M4A
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center justify-center gap-3 pt-1">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          fileInputRef.current?.click();
                        }}
                        className="px-5 py-2.5 rounded-lg bg-[#E5A93C] hover:bg-[#EEB854] text-[#111215] font-semibold text-sm inline-flex items-center gap-2 transition-colors cursor-pointer"
                      >
                        <Upload size={16} />
                        Choose Audio File
                      </button>

                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleLoadDemo();
                        }}
                        className="px-4 py-2.5 rounded-lg bg-[#181A1F] hover:bg-[#23262F] border border-[#2D313C] text-[#EFECE6] text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
                      >
                        <Sparkles size={15} className="text-[#38C6B4]" />
                        Try Demo Track
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* ERROR: Recovery State */}
              {appState === 'error' && (
                <div className="rounded-xl border border-red-500/30 bg-red-500/[0.06] p-8 text-center space-y-4">
                  <div className="w-12 h-12 mx-auto rounded-xl bg-red-500/15 flex items-center justify-center text-red-400">
                    <AlertCircle size={24} />
                  </div>
                  <div className="space-y-1">
                    <p className="text-base font-semibold text-red-200">Unable to process audio</p>
                    <p className="text-sm text-red-200/70 max-w-md mx-auto">{errorMsg}</p>
                  </div>
                  <div className="flex items-center justify-center gap-3 pt-1">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="px-4 py-2 rounded-lg bg-[#E5A93C] text-[#111215] text-sm font-semibold hover:bg-[#EEB854] transition-colors cursor-pointer"
                    >
                      Choose Another File
                    </button>
                    <button
                      type="button"
                      onClick={handleReset}
                      className="px-4 py-2 rounded-lg bg-[#1E2128] border border-[#2D313C] text-[#EFECE6] text-sm hover:bg-[#272B34] transition-colors cursor-pointer"
                    >
                      Reset
                    </button>
                  </div>
                </div>
              )}

              {/* LOADED / PROCESSING / DONE: Active Deck */}
              {fileInfo && (appState === 'loaded' || appState === 'processing' || appState === 'done') && (
                <>
                  {/* Loaded file strip */}
                  <div
                    onDragEnter={(e) => {
                      e.preventDefault();
                      setDragOver(true);
                    }}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragOver(true);
                    }}
                    onDragLeave={() => setDragOver(false)}
                    onDrop={handleDrop}
                    className={`flex flex-wrap items-center justify-between gap-3 px-4 py-3 rounded-xl border transition-colors ${
                      dragOver
                        ? 'border-[#E5A93C] bg-[#E5A93C]/10'
                        : 'border-[#272B34] bg-[#13151A]'
                    }`}
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="w-9 h-9 rounded-lg bg-[#1E2128] border border-[#2D313C] flex items-center justify-center text-[#38C6B4] flex-shrink-0">
                        <FileAudio size={18} />
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <p className="text-sm font-semibold text-[#EFECE6] truncate">{fileInfo.name}</p>
                          {fileInfo.isDemo && (
                            <span className="font-mono-tech text-[10px] px-1.5 py-0.5 rounded bg-[#38C6B4]/15 text-[#38C6B4] border border-[#38C6B4]/30">
                              DEMO
                            </span>
                          )}
                        </div>
                        <p className="font-mono-tech text-[11px] text-[#8C919D]">
                          {formatDuration(fileInfo.duration)} · {fileInfo.channels === 2 ? 'Stereo' : 'Mono'} ·{' '}
                          {Math.round(fileInfo.sampleRate / 100) / 10} kHz · {formatSize(fileInfo.size)}
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={appState === 'processing'}
                        onClick={() => fileInputRef.current?.click()}
                        className="px-3 py-1.5 rounded-lg bg-[#1E2128] hover:bg-[#272B34] border border-[#2D313C] text-xs font-medium text-[#EFECE6] transition-colors cursor-pointer disabled:opacity-40"
                      >
                        Replace
                      </button>
                      <button
                        type="button"
                        disabled={appState === 'processing'}
                        onClick={handleReset}
                        title="Reset"
                        aria-label="Reset"
                        className="p-1.5 rounded-lg bg-[#1E2128] hover:bg-[#272B34] border border-[#2D313C] text-[#989DA8] hover:text-[#EFECE6] transition-colors cursor-pointer disabled:opacity-40"
                      >
                        <RotateCcw size={14} />
                      </button>
                    </div>
                  </div>

                  {/* Interactive Waveform & A/B Player */}
                  <WaveformDeck
                    originalPeaks={originalPeaks}
                    processedPeaks={processedPeaks}
                    activeTrack={activeTrack}
                    onSelectTrack={handleSelectTrack}
                    isPlaying={isPlaying}
                    onTogglePlay={handleTogglePlay}
                    currentTime={currentTime}
                    duration={activeDuration}
                    onSeek={handleSeek}
                    isProcessing={appState === 'processing'}
                    processingPercent={overallPercent}
                    processingStepName={progress?.stepName}
                  />

                  {/* Primary Action Row */}
                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      type="button"
                      disabled={appState === 'processing' || !anyActive}
                      onClick={() => void handleProcess()}
                      className="flex-1 min-w-[210px] py-3 px-5 rounded-xl bg-[#E5A93C] hover:bg-[#EEB854] text-[#111215] font-semibold text-sm flex items-center justify-center gap-2 transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-wait"
                    >
                      {appState === 'processing' ? (
                        <>
                          <Loader2 size={17} className="animate-spin" />
                          <span>
                            Processing · Step {Math.max(1, progress?.step ?? 1)}/{progress?.totalSteps ?? PROCESSING_STEPS.length} ({overallPercent}%)
                          </span>
                        </>
                      ) : processedBuffer ? (
                        <>
                          <RefreshCw size={16} />
                          <span>{isInstrumentalOnly ? 'Re-extract Instrumental' : 'Generate New Variant'}</span>
                        </>
                      ) : isInstrumentalOnly ? (
                        <>
                          <MicOff size={16} />
                          <span>Remove Vocals</span>
                        </>
                      ) : toggles.vocalRemover ? (
                        <>
                          <Sliders size={16} />
                          <span>Remove Vocals &amp; Process</span>
                        </>
                      ) : (
                        <>
                          <Sliders size={16} />
                          <span>Process Track</span>
                        </>
                      )}
                    </button>

                    {processedBuffer && appState === 'done' && (
                      <button
                        type="button"
                        onClick={handleDownload}
                        className="py-3 px-5 rounded-xl bg-[#38C6B4]/15 hover:bg-[#38C6B4]/25 border border-[#38C6B4]/40 text-[#38C6B4] font-semibold text-sm flex items-center justify-center gap-2 transition-colors cursor-pointer"
                      >
                        <Download size={16} />
                        <span>Download WAV</span>
                      </button>
                    )}
                  </div>

                  {/* Output Telemetry */}
                  {appState === 'done' && metrics && processedBuffer && (
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-1">
                      <MetricCell
                        label="Fingerprint Delta"
                        value={`~${metrics.fingerprintDeltaPct}%`}
                        accent="amber"
                      />
                      <MetricCell
                        label="Duration"
                        value={`${processedBuffer.duration.toFixed(2)} s`}
                        sub={`${metrics.durationDeltaMs >= 0 ? '+' : ''}${metrics.durationDeltaMs} ms`}
                      />
                      <MetricCell
                        label="Peak Level"
                        value={`${metrics.processedPeakDb.toFixed(1)} dBFS`}
                        sub={`was ${metrics.originalPeakDb.toFixed(1)} dB`}
                        accent="teal"
                      />
                      <MetricCell
                        label="RMS Loudness"
                        value={`${metrics.processedRmsDb.toFixed(1)} dB`}
                        sub={`preset: ${PRESETS.find((p) => p.id === params?.preset)?.label ?? 'Balanced'}`}
                      />
                    </div>
                  )}
                </>
              )}
            </div>

            {/* Compact CLI Tip */}
            <div className="rounded-xl border border-[#22252D] bg-[#14161B] px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[#8C919D]">
              <span>Need batch terminal processing with FFmpeg and MP3/FLAC export?</span>
              <code className="font-mono-tech text-[11px] px-2 py-1 rounded bg-[#0C0D10] border border-[#272B34] text-[#EFECE6]">
                {toggles.vocalRemover
                  ? 'python audio_unique.py input.mp3 output.mp3 --remove-vocals'
                  : 'python audio_unique.py input.mp3 output.mp3'}
              </code>
            </div>
          </section>

          {/* RIGHT: VOCAL REMOVER + 9-MODULE DSP SIGNAL CHAIN RACK */}
          <aside className="lg:col-span-5 xl:col-span-4 chassis-panel rounded-2xl p-5 space-y-3.5">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="font-mono-tech text-xs uppercase tracking-[0.14em] text-[#989DA8]">
                  Signal Chain
                </h2>
                <p className="text-xs text-[#626774] mt-0.5">
                  {toggles.vocalRemover
                    ? `Vocal Remover + ${dspEnabledCount}/${CHAIN_MODULES.length} DSP`
                    : `${dspEnabledCount} of ${CHAIN_MODULES.length} modules active`}
                </p>
              </div>
              {appState === 'done' && (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#38C6B4]/15 border border-[#38C6B4]/30 text-[11px] font-medium text-[#38C6B4]">
                  <Check size={12} />
                  Ready
                </span>
              )}
            </div>

            {/* Vocal Remover (Instrumental Mode) */}
            <div
              className={`rounded-xl border p-3 transition-colors space-y-2.5 ${
                toggles.vocalRemover
                  ? 'border-[#38C6B4]/45 bg-[#38C6B4]/[0.07]'
                  : 'border-[#23262E] bg-[#121419]'
              }`}
            >
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <div
                    className={`w-7 h-7 rounded-lg flex items-center justify-center flex-shrink-0 border ${
                      toggles.vocalRemover
                        ? 'bg-[#38C6B4]/20 border-[#38C6B4]/40 text-[#38C6B4]'
                        : 'bg-[#181A1F] border-[#272B34] text-[#8C919D]'
                    }`}
                  >
                    <MicOff size={14} />
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-xs font-semibold text-[#EFECE6]">Remove Vocals</span>
                      {appState === 'processing' && progress?.step === 1 && toggles.vocalRemover && (
                        <span className="w-1.5 h-1.5 rounded-full bg-[#E5A93C] animate-pulse" />
                      )}
                    </div>
                    <p className="text-[11px] text-[#7D8290]">
                      Keep instrumental &amp; bass · STFT
                    </p>
                  </div>
                </div>

                <button
                  type="button"
                  role="switch"
                  aria-checked={toggles.vocalRemover}
                  aria-label="Toggle vocal remover"
                  disabled={appState === 'processing'}
                  onClick={() => toggleModule('vocalRemover')}
                  className={`relative w-10 h-5.5 rounded-full transition-colors flex-shrink-0 cursor-pointer disabled:opacity-40 ${
                    toggles.vocalRemover ? 'bg-[#38C6B4]' : 'bg-[#2A2E38]'
                  }`}
                >
                  <span
                    className={`block w-4 h-4 rounded-full bg-[#111215] transition-transform ${
                      toggles.vocalRemover ? 'translate-x-5' : 'translate-x-0.5'
                    }`}
                  />
                </button>
              </div>

              {toggles.vocalRemover && (
                <div className="flex items-center justify-between gap-2 pt-0.5">
                  <div className="inline-flex items-center rounded-md bg-[#0C0D10] p-0.5 border border-[#23262E]">
                    {VOCAL_STRENGTHS.map((s) => {
                      const active = vocalStrength === s.id;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          disabled={appState === 'processing'}
                          onClick={() => setVocalStrength(s.id)}
                          className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors cursor-pointer disabled:opacity-40 ${
                            active
                              ? 'bg-[#38C6B4]/20 text-[#38C6B4]'
                              : 'text-[#8C919D] hover:text-[#EFECE6]'
                          }`}
                        >
                          {s.label}
                        </button>
                      );
                    })}
                  </div>

                  <button
                    type="button"
                    disabled={appState === 'processing'}
                    onClick={isInstrumentalOnly ? enableAllDspModules : setInstrumentalOnlyMode}
                    className="font-mono-tech text-[10px] px-2 py-1 rounded border border-[#2D313C] bg-[#181A1F] hover:bg-[#22252E] text-[#989DA8] hover:text-[#EFECE6] transition-colors cursor-pointer disabled:opacity-40"
                  >
                    {isInstrumentalOnly ? '+ Enable DSP' : 'Music only'}
                  </button>
                </div>
              )}
            </div>

            {/* Intensity Preset Selector */}
            <div className="space-y-1.5">
              <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#0C0D10] border border-[#23262E]">
                {PRESETS.map((item) => {
                  const selected = preset === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      disabled={appState === 'processing'}
                      onClick={() => setPreset(item.id)}
                      className={`py-1.5 px-2 rounded-md text-xs font-medium transition-colors cursor-pointer disabled:opacity-40 ${
                        selected
                          ? 'bg-[#E5A93C] text-[#111215] font-semibold'
                          : 'text-[#8C919D] hover:text-[#EFECE6]'
                      }`}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>
              <p className="text-[11px] text-[#626774] leading-relaxed">{activePresetInfo.hint}</p>
            </div>

            {/* Vertical 9-Module Rack */}
            <div className="divide-y divide-[#22252D] rounded-xl border border-[#23262E] bg-[#121419] overflow-hidden">
              {CHAIN_MODULES.map((mod) => {
                const enabled = toggles[mod.toggleKey];
                const isRunningStep =
                  appState === 'processing' && progress && progress.step === mod.stepIndex && enabled;
                const isDoneStep =
                  (appState === 'processing' && progress && progress.step > mod.stepIndex && enabled) ||
                  (appState === 'done' && enabled);

                return (
                  <div
                    key={mod.code}
                    className={`flex items-center justify-between gap-2 px-3 py-2.5 transition-colors ${
                      isRunningStep ? 'bg-[#E5A93C]/10' : ''
                    }`}
                  >
                    <button
                      type="button"
                      disabled={appState === 'processing'}
                      onClick={() => toggleModule(mod.toggleKey)}
                      className="flex items-center gap-2.5 min-w-0 text-left cursor-pointer disabled:cursor-wait group"
                      title={enabled ? 'Bypass module' : 'Enable module'}
                    >
                      {/* Status LED */}
                      <span
                        className={`w-2 h-2 rounded-full flex-shrink-0 transition-colors ${
                          isRunningStep
                            ? 'bg-[#E5A93C] animate-pulse'
                            : isDoneStep
                              ? 'bg-[#38C6B4]'
                              : enabled
                                ? 'bg-[#E5A93C]/70'
                                : 'bg-[#353945]'
                        }`}
                      />
                      <span className="font-mono-tech text-[10px] text-[#626774]">{mod.code}</span>
                      <span
                        className={`text-xs font-medium truncate transition-colors ${
                          enabled ? 'text-[#EFECE6] group-hover:text-white' : 'text-[#5D626E] line-through'
                        }`}
                      >
                        {mod.title}
                      </span>
                    </button>

                    <div className="flex items-center gap-2 flex-shrink-0">
                      <span
                        className={`font-mono-tech text-[11px] ${
                          !enabled
                            ? 'text-[#525663]'
                            : appState === 'done'
                              ? 'text-[#E5A93C]'
                              : 'text-[#8C919D]'
                        }`}
                      >
                        {mod.formatValue(appState === 'done' || appState === 'processing' ? params : null, enabled)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </aside>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-[#1E2128] py-3.5">
        <div className="max-w-6xl mx-auto px-5 flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[11px] text-[#626774]">
          <span>AUDIO UNIQUE · WSOLA + BIQUAD EQ + FFT CONVOLVER</span>
          <span>WEB AUDIO API · MIT LICENSE</span>
        </div>
      </footer>
    </div>
  );
}

function MetricCell({
  label,
  value,
  sub,
  accent,
}: {
  label: string;
  value: string;
  sub?: string;
  accent?: 'amber' | 'teal';
}) {
  return (
    <div className="rounded-lg border border-[#23262E] bg-[#0C0D10] px-3 py-2.5">
      <p className="text-[10px] uppercase tracking-[0.08em] text-[#626774]">{label}</p>
      <p
        className={`font-mono-tech text-sm font-semibold mt-0.5 ${
          accent === 'amber'
            ? 'text-[#E5A93C]'
            : accent === 'teal'
              ? 'text-[#38C6B4]'
              : 'text-[#EFECE6]'
        }`}
      >
        {value}
      </p>
      {sub && <p className="font-mono-tech text-[10px] text-[#626774] mt-0.5 truncate">{sub}</p>}
    </div>
  );
}

function formatDuration(seconds: number): string {
  const min = Math.floor(seconds / 60);
  const sec = Math.floor(seconds % 60);
  return `${min}:${sec.toString().padStart(2, '0')}`;
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
