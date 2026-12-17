import { useEffect, useRef } from 'react';
import { Pause, Play } from 'lucide-react';

interface WaveformDeckProps {
  originalPeaks: Float32Array | null;
  processedPeaks: Float32Array | null;
  activeTrack: 'original' | 'processed';
  onSelectTrack: (track: 'original' | 'processed') => void;
  isPlaying: boolean;
  onTogglePlay: () => void;
  currentTime: number;
  duration: number;
  onSeek: (fraction: number) => void;
  isProcessing: boolean;
  processingPercent: number;
  processingStepName?: string;
}

export function WaveformDeck({
  originalPeaks,
  processedPeaks,
  activeTrack,
  onSelectTrack,
  isPlaying,
  onTogglePlay,
  currentTime,
  duration,
  onSeek,
  isProcessing,
  processingPercent,
  processingStepName,
}: WaveformDeckProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const hasProcessed = Boolean(processedPeaks);
  const activePeaks = activeTrack === 'processed' && processedPeaks ? processedPeaks : originalPeaks;
  const ghostPeaks =
    activeTrack === 'processed' && originalPeaks
      ? originalPeaks
      : activeTrack === 'original' && processedPeaks
        ? processedPeaks
        : null;

  const progress = duration > 0 ? Math.max(0, Math.min(1, currentTime / duration)) : 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const draw = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(200, Math.floor(rect.width));
      const height = 160;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr;
        canvas.height = height * dpr;
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const midY = height / 2;

      // Центральная линия 0 dB
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(width, midY);
      ctx.stroke();

      // Опорные уровни -6 dB
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.035)';
      ctx.setLineDash([3, 5]);
      for (const frac of [0.25, 0.75]) {
        ctx.beginPath();
        ctx.moveTo(0, height * frac);
        ctx.lineTo(width, height * frac);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      const activeColor = activeTrack === 'processed' ? '#E5A93C' : '#38C6B4';
      const activeDim =
        activeTrack === 'processed' ? 'rgba(229, 169, 60, 0.34)' : 'rgba(56, 198, 180, 0.34)';
      const ghostColor =
        activeTrack === 'processed' ? 'rgba(56, 198, 180, 0.16)' : 'rgba(229, 169, 60, 0.16)';

      // Силуэт второго трека для визуального сравнения A/B
      if (ghostPeaks && ghostPeaks.length > 0) {
        const count = ghostPeaks.length;
        const stepX = width / count;
        const barW = Math.max(1.5, stepX * 0.56);
        ctx.fillStyle = ghostColor;
        for (let i = 0; i < count; i++) {
          const amp = Math.max(0.03, ghostPeaks[i]) * (height * 0.35);
          const x = i * stepX + (stepX - barW) / 2;
          ctx.fillRect(x, midY - amp, barW, amp * 2);
        }
      }

      // Активная осциллограмма
      if (activePeaks && activePeaks.length > 0) {
        const count = activePeaks.length;
        const stepX = width / count;
        const barW = Math.max(2, stepX * 0.58);
        const playheadX = isProcessing ? (processingPercent / 100) * width : progress * width;

        for (let i = 0; i < count; i++) {
          const amp = Math.max(0.035, activePeaks[i]) * (height * 0.36);
          const x = i * stepX + (stepX - barW) / 2;
          const isPast = x + barW / 2 <= playheadX;
          ctx.fillStyle = isProcessing
            ? isPast
              ? '#E5A93C'
              : 'rgba(152, 157, 168, 0.25)'
            : isPast
              ? activeColor
              : activeDim;

          const r = Math.min(barW / 2, 1.5);
          drawRoundedBar(ctx, x, midY - amp, barW, amp * 2, r);
        }

        // Линия воспроизведения / сканирования
        if (isProcessing || progress > 0) {
          const cursorX = Math.max(1, Math.min(width - 1, playheadX));
          ctx.strokeStyle = isProcessing ? '#E5A93C' : '#EFECE6';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(cursorX, 8);
          ctx.lineTo(cursorX, height - 8);
          ctx.stroke();

          ctx.fillStyle = isProcessing ? '#E5A93C' : '#EFECE6';
          ctx.beginPath();
          ctx.arc(cursorX, 8, 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.restore();
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [activePeaks, ghostPeaks, activeTrack, progress, isProcessing, processingPercent]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (isProcessing || !duration) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const fraction = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(fraction);
  };

  return (
    <div className="rounded-xl border border-[#272B34] bg-[#0C0D10] overflow-hidden">
      {/* Верхняя полоса осциллографа: метки канала и A/B-переключатель */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-[#1E2128] bg-[#101216]">
        <div className="flex items-center gap-2.5">
          <span
            className="w-2 h-2 rounded-full"
            style={{
              backgroundColor: isProcessing
                ? '#E5A93C'
                : activeTrack === 'processed'
                  ? '#E5A93C'
                  : '#38C6B4',
            }}
          />
          <span className="font-mono-tech text-[11px] uppercase tracking-[0.12em] text-[#989DA8]">
            {isProcessing
              ? `DSP · ${processingStepName || 'Обработка'}`
              : activeTrack === 'processed'
                ? 'ВЫХОД B · УНИКАЛИЗИРОВАННЫЙ'
                : 'ВХОД A · ОРИГИНАЛ'}
          </span>
        </div>

        {/* Переключатель A / B */}
        <div
          className="inline-flex items-center rounded-lg bg-[#181A1F] p-0.5 border border-[#272B34]"
          role="tablist"
          aria-label="Сравнение A/B"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTrack === 'original'}
            disabled={isProcessing}
            onClick={() => onSelectTrack('original')}
            className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer disabled:opacity-40 ${
              activeTrack === 'original'
                ? 'bg-[#38C6B4]/20 text-[#38C6B4] border border-[#38C6B4]/35'
                : 'text-[#8C919D] hover:text-[#EFECE6] border border-transparent'
            }`}
          >
            A · Оригинал
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTrack === 'processed'}
            disabled={!hasProcessed || isProcessing}
            onClick={() => onSelectTrack('processed')}
            className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
              activeTrack === 'processed'
                ? 'bg-[#E5A93C]/20 text-[#E5A93C] border border-[#E5A93C]/35'
                : 'text-[#8C919D] hover:text-[#EFECE6] border border-transparent'
            }`}
          >
            B · Обработанный
          </button>
        </div>
      </div>

      {/* Поле осциллограммы с кликом для перемотки */}
      <div
        ref={containerRef}
        onClick={handleCanvasClick}
        className={`relative studio-grid select-none ${
          isProcessing ? 'cursor-wait' : 'cursor-pointer'
        }`}
        title={isProcessing ? 'Идёт обработка...' : 'Нажмите на волну, чтобы перемотать'}
      >
        <canvas ref={canvasRef} className="block w-full h-[160px]" />

        {/* Подписи уровней слева */}
        <div className="pointer-events-none absolute top-1.5 left-2.5 px-1.5 py-0.5 rounded bg-[#0C0D10]/80 font-mono-tech text-[10px] text-[#7D8290]">
          0 dBFS
        </div>
        <div className="pointer-events-none absolute bottom-1.5 left-2.5 px-1.5 py-0.5 rounded bg-[#0C0D10]/80 font-mono-tech text-[10px] text-[#7D8290]">
          {hasProcessed && !isProcessing ? 'Фоновый силуэт — второй канал' : 'Нажмите на волну для перемотки'}
        </div>

        {/* Оверлей процента во время обработки */}
        {isProcessing && (
          <div className="pointer-events-none absolute top-2 right-3 px-2 py-0.5 rounded bg-[#181A1F]/90 border border-[#E5A93C]/35 font-mono-tech text-[11px] text-[#E5A93C]">
            {processingPercent}%
          </div>
        )}
      </div>

      {/* Транспортная панель */}
      <div className="flex items-center justify-between gap-4 px-4 py-3 border-t border-[#1E2128] bg-[#121419]">
        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={isProcessing}
            onClick={onTogglePlay}
            aria-label={isPlaying ? 'Пауза' : 'Воспроизвести'}
            className={`w-9 h-9 rounded-lg flex items-center justify-center transition-colors cursor-pointer disabled:opacity-40 ${
              activeTrack === 'processed'
                ? 'bg-[#E5A93C] text-[#111215] hover:bg-[#EEB854]'
                : 'bg-[#38C6B4] text-[#111215] hover:bg-[#4AD4C2]'
            }`}
          >
            {isPlaying ? <Pause size={16} /> : <Play size={16} className="translate-x-[1px]" />}
          </button>

          <div className="font-mono-tech text-xs text-[#EFECE6]">
            <span>{formatPreciseTime(currentTime)}</span>
            <span className="text-[#626774] mx-1.5">/</span>
            <span className="text-[#989DA8]">{formatPreciseTime(duration)}</span>
          </div>
        </div>

        <div className="hidden sm:flex items-center gap-4 font-mono-tech text-[11px] text-[#626774]">
          {hasProcessed && (
            <span>Переключайте A / B прямо во время воспроизведения</span>
          )}
        </div>
      </div>
    </div>
  );
}

function drawRoundedBar(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  if (h < r * 2) {
    ctx.fillRect(x, y, w, h);
    return;
  }
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
  ctx.fill();
}

function formatPreciseTime(seconds: number): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const tenths = Math.floor((safe - Math.floor(safe)) * 10);
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}.${tenths}`;
}
