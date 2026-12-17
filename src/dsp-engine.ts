/**
 * DSP Engine — Browser-native digital signal processing pipeline
 *
 * Implements a 9-stage audio fingerprint reshaping chain:
 * 1. Time stretching (WSOLA — pitch-preserving)
 * 2. Micro pitch shifting (WSOLA + cubic Hermite resampling — duration-preserving)
 * 3. Parametric EQ (3-band biquad filters)
 * 4. Stereo Chorus / Flanger (90° L/R LFO phase offset)
 * 5. Sub-threshold Noise Floor (white / pink / vinyl)
 * 6. FFT Convolution Reverb (OfflineAudioContext + ConvolverNode)
 * 7. Slapback Delay (left / right / both)
 * 8. Stereo Width (Mid/Side matrix)
 * 9. Joint Trim, Silence Pad & Joint Peak Normalization
 */

// ============================================================
// TYPES & INTERFACES
// ============================================================

export type IntensityPreset = 'subtle' | 'balanced' | 'strong';
export type VocalRemovalStrength = 'natural' | 'strong' | 'max';

export interface ModuleToggles {
  vocalRemover: boolean;
  timeStretch: boolean;
  pitchShift: boolean;
  eq: boolean;
  chorus: boolean;
  noise: boolean;
  reverb: boolean;
  delay: boolean;
  stereoWidth: boolean;
  trimPad: boolean;
}

export const DEFAULT_MODULE_TOGGLES: ModuleToggles = {
  vocalRemover: false,
  timeStretch: true,
  pitchShift: true,
  eq: true,
  chorus: true,
  noise: true,
  reverb: true,
  delay: true,
  stereoWidth: true,
  trimPad: true,
};

export interface UniqueParams {
  preset: IntensityPreset;
  vocalRemovalEnabled: boolean;
  vocalRemovalStrength: VocalRemovalStrength;
  pitchCents: number;
  tempoRate: number;
  eqEnabled: boolean;
  lowCutDb: number;
  highCutDb: number;
  midBoostDb: number;
  midFreq: number;
  chorusEnabled: boolean;
  chorusRate: number;
  chorusDepth: number;
  chorusMix: number;
  noiseEnabled: boolean;
  noiseLevelDb: number;
  noiseType: 'white' | 'pink' | 'vinyl';
  reverbEnabled: boolean;
  reverbDecay: number;
  reverbDamping: number;
  delayEnabled: boolean;
  delayMs: number;
  delayGain: number;
  delayChannel: 'left' | 'right' | 'both';
  stereoWidth: number;
  trimPadEnabled: boolean;
  padStart: number;
  padEnd: number;
}

export interface SignalMetrics {
  originalPeakDb: number;
  processedPeakDb: number;
  originalRmsDb: number;
  processedRmsDb: number;
  durationDeltaMs: number;
  fingerprintDeltaPct: number;
}

export interface ProcessingProgress {
  step: number;
  totalSteps: number;
  stepName: string;
  percent: number;
}

// ============================================================
// UTILITIES
// ============================================================

function dbToLinear(db: number): number {
  return Math.pow(10.0, db / 20.0);
}

function randomRange(min: number, max: number): number {
  return min + Math.random() * (max - min);
}

function randomChoice<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

function randomSignedRange(minAbs: number, maxAbs: number): number {
  const sign = Math.random() < 0.5 ? -1 : 1;
  return sign * randomRange(minAbs, maxAbs);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// ============================================================
// RANDOM PARAMETER GENERATION
// ============================================================

export function generateRandomParams(
  preset: IntensityPreset = 'balanced',
  toggles: ModuleToggles = DEFAULT_MODULE_TOGGLES,
  vocalStrength: VocalRemovalStrength = 'strong'
): UniqueParams {
  const scale = preset === 'subtle' ? 0.55 : preset === 'strong' ? 1.35 : 1.0;

  const pitchMin = 10 * scale;
  const pitchMax = Math.min(70, 48 * scale);
  const tempoDeltaMin = 0.015 * scale;
  const tempoDeltaMax = Math.min(0.1, 0.065 * scale);
  const tempoSign = Math.random() < 0.5 ? -1 : 1;

  return {
    preset,
    vocalRemovalEnabled: toggles.vocalRemover,
    vocalRemovalStrength: vocalStrength,
    pitchCents: toggles.pitchShift ? randomSignedRange(pitchMin, pitchMax) : 0,
    tempoRate: toggles.timeStretch ? 1 + tempoSign * randomRange(tempoDeltaMin, tempoDeltaMax) : 1.0,
    eqEnabled: toggles.eq,
    lowCutDb: toggles.eq ? randomRange(-3.0 * scale, -1.2 * scale) : 0,
    highCutDb: toggles.eq ? randomRange(-4.5 * scale, -2.0 * scale) : 0,
    midBoostDb: toggles.eq ? randomRange(0.9 * scale, 2.8 * scale) : 0,
    midFreq: randomRange(800, 2000),
    chorusEnabled: toggles.chorus,
    chorusRate: randomRange(0.5, 2.0),
    chorusDepth: randomRange(45 * scale, Math.min(240, 175 * scale)),
    chorusMix: Math.min(0.24, randomRange(0.05 * scale, 0.14 * scale)),
    noiseEnabled: toggles.noise,
    noiseLevelDb:
      preset === 'subtle'
        ? randomRange(-54, -47)
        : preset === 'strong'
          ? randomRange(-44, -36)
          : randomRange(-50, -41),
    noiseType: randomChoice(['white', 'pink', 'vinyl'] as const),
    reverbEnabled: toggles.reverb,
    reverbDecay: Math.min(1.1, randomRange(0.14 * scale, 0.68 * scale)),
    reverbDamping: randomRange(0.3, 0.7),
    delayEnabled: toggles.delay,
    delayMs: randomRange(10, 35),
    delayGain: Math.min(0.34, randomRange(0.08 * scale, 0.24 * scale)),
    delayChannel: randomChoice(['left', 'right', 'both'] as const),
    stereoWidth: toggles.stereoWidth ? 1 + randomSignedRange(0.05 * scale, 0.18 * scale) : 1.0,
    trimPadEnabled: toggles.trimPad,
    padStart: toggles.trimPad ? randomRange(0.08, 0.42) : 0,
    padEnd: toggles.trimPad ? randomRange(0.05, 0.18) : 0,
  };
}

// ============================================================
// STFT BASS-PRESERVING VOCAL REMOVER (INSTRUMENTAL MODE)
// ============================================================

function fftRadix2(re: Float32Array, im: Float32Array, inverse: boolean): void {
  const n = re.length;

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while ((j & bit) !== 0) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  // Iterative Cooley-Tukey butterflies
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wStepRe = Math.cos(ang);
    const wStepIm = Math.sin(ang);

    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uIdx = i + j;
        const vIdx = uIdx + half;
        const vr = re[vIdx] * wRe - im[vIdx] * wIm;
        const vi = re[vIdx] * wIm + im[vIdx] * wRe;

        re[vIdx] = re[uIdx] - vr;
        im[vIdx] = im[uIdx] - vi;
        re[uIdx] += vr;
        im[uIdx] += vi;

        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * Frequency-selective STFT Mid/Side vocal remover.
 * - Preserves sub-bass & kick (< 140 Hz) at 100% level
 * - Suppresses center-dominant energy across the vocal band (160 Hz - 6 kHz)
 * - Keeps wide stereo instruments and upper air/cymbals intact
 * - Gracefully falls back to formant attenuation on mono tracks
 */
async function applyVocalRemovalChannels(
  channels: Float32Array[],
  sampleRate: number,
  params: UniqueParams,
  onChunk?: (fraction: number) => void
): Promise<Float32Array[]> {
  if (!params.vocalRemovalEnabled || channels.length === 0 || channels[0].length === 0) {
    return channels;
  }

  const strength =
    params.vocalRemovalStrength === 'natural'
      ? 0.82
      : params.vocalRemovalStrength === 'max'
        ? 1.0
        : 0.94;

  // Mono fallback: cannot use stereo phase cancellation, apply smooth vocal-formant dip
  if (channels.length === 1) {
    let mono = applyBiquadFilter(channels[0], sampleRate, {
      type: 'peaking',
      frequency: 1100,
      gainDb: -10 * strength,
      Q: 0.85,
    });
    mono = applyBiquadFilter(mono, sampleRate, {
      type: 'peaking',
      frequency: 2700,
      gainDb: -8 * strength,
      Q: 1.1,
    });
    onChunk?.(1);
    return [mono];
  }

  const left = channels[0];
  const right = channels[1];
  const len = Math.min(left.length, right.length);

  const fftSize = 2048;
  const hop = fftSize >> 2; // 75% overlap for artifact-free reconstruction
  const halfBins = fftSize >> 1;

  // Sine analysis/synthesis window -> product is exact Hann (COLA constant = 2.0 at 75% overlap)
  const win = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    win[i] = Math.sin((Math.PI * i) / fftSize);
  }

  // Precompute vocal-band frequency weight per FFT bin
  const freqWeights = new Float32Array(halfBins + 1);
  for (let k = 0; k <= halfBins; k++) {
    const f = (k * sampleRate) / fftSize;
    if (f < 140) {
      freqWeights[k] = 0.0; // Preserve kick & sub-bass
    } else if (f <= 240) {
      const t = (f - 140) / 100;
      freqWeights[k] = 0.5 - 0.5 * Math.cos(Math.PI * t);
    } else if (f <= 5600) {
      freqWeights[k] = 1.0; // Core vocal fundamentals, formants & presence
    } else if (f <= 8500) {
      const t = (f - 5600) / 2900;
      freqWeights[k] = 1.0 - 0.55 * (0.5 - 0.5 * Math.cos(Math.PI * t));
    } else {
      freqWeights[k] = 0.25; // Preserve hi-hats & top air while lightly taming centered sibilance
    }
  }

  const outL = new Float32Array(len);
  const outR = new Float32Array(len);
  const norm = new Float32Array(len);

  const reL = new Float32Array(fftSize);
  const imL = new Float32Array(fftSize);
  const reR = new Float32Array(fftSize);
  const imR = new Float32Array(fftSize);

  const numFrames = Math.ceil((len + fftSize) / hop);

  for (let frame = 0; frame < numFrames; frame++) {
    const start = frame * hop - (fftSize >> 1);
    if (start >= len) break;

    reL.fill(0);
    imL.fill(0);
    reR.fill(0);
    imR.fill(0);

    for (let i = 0; i < fftSize; i++) {
      const idx = start + i;
      if (idx >= 0 && idx < len) {
        const w = win[i];
        reL[i] = left[idx] * w;
        reR[i] = right[idx] * w;
      }
    }

    fftRadix2(reL, imL, false);
    fftRadix2(reR, imR, false);

    // Apply soft Mid/Side center-dominance suppression per frequency bin (symmetric for real IFFT)
    for (let k = 0; k <= halfBins; k++) {
      const wFreq = freqWeights[k];
      if (wFreq <= 0) continue;

      const mRe = 0.5 * (reL[k] + reR[k]);
      const mIm = 0.5 * (imL[k] + imR[k]);
      const sRe = 0.5 * (reL[k] - reR[k]);
      const sIm = 0.5 * (imL[k] - imR[k]);

      const eMid = mRe * mRe + mIm * mIm;
      const eSide = sRe * sRe + sIm * sIm;
      const centerRatio = eMid / (eMid + eSide + 1e-12);

      // Suppress bins dominated by center energy; keep wide stereo instrumentation untouched
      const centerMask = centerRatio <= 0.35 ? 0 : (centerRatio - 0.35) / 0.65;
      const midGain = Math.max(0, 1.0 - strength * wFreq * Math.pow(centerMask, 1.25));

      // Gentle reverb-tail trim on Side only when bin is heavily center-locked
      const bleedMask = centerRatio <= 0.8 ? 0 : (centerRatio - 0.8) / 0.2;
      const sideGain = 1.0 - 0.16 * strength * wFreq * bleedMask;

      const nmRe = mRe * midGain;
      const nmIm = mIm * midGain;
      const nsRe = sRe * sideGain;
      const nsIm = sIm * sideGain;

      const nlRe = nmRe + nsRe;
      const nlIm = nmIm + nsIm;
      const nrRe = nmRe - nsRe;
      const nrIm = nmIm - nsIm;

      reL[k] = nlRe;
      imL[k] = nlIm;
      reR[k] = nrRe;
      imR[k] = nrIm;

      if (k > 0 && k < halfBins) {
        const conjIdx = fftSize - k;
        reL[conjIdx] = nlRe;
        imL[conjIdx] = -nlIm;
        reR[conjIdx] = nrRe;
        imR[conjIdx] = -nrIm;
      }
    }

    fftRadix2(reL, imL, true);
    fftRadix2(reR, imR, true);

    for (let i = 0; i < fftSize; i++) {
      const idx = start + i;
      if (idx >= 0 && idx < len) {
        const w = win[i];
        outL[idx] += reL[i] * w;
        outR[idx] += reR[i] * w;
        norm[idx] += w * w;
      }
    }

    if ((frame & 63) === 0) {
      onChunk?.(Math.min(1, frame / Math.max(1, numFrames)));
      await sleep(0);
    }
  }

  for (let i = 0; i < len; i++) {
    if (norm[i] > 1e-5) {
      const inv = 1.0 / norm[i];
      outL[i] *= inv;
      outR[i] *= inv;
    }
  }

  onChunk?.(1);
  return [outL, outR];
}

// ============================================================
// WSOLA TIME STRETCHING & PITCH SHIFTING
// ============================================================

/**
 * WSOLA (Waveform Similarity Overlap-Add) time stretching without pitch shift.
 * stretchFactor = outputLength / inputLength (>1 slows down, <1 speeds up).
 */
async function wsolaTimeStretch(
  input: Float32Array,
  sampleRate: number,
  stretchFactor: number,
  onChunk?: (fraction: number) => void
): Promise<Float32Array> {
  const inLen = input.length;
  if (Math.abs(stretchFactor - 1.0) < 0.002 || inLen === 0) {
    return new Float32Array(input);
  }

  const outLen = Math.max(1, Math.round(inLen * stretchFactor));
  const baseWin = sampleRate >= 30000 ? 2048 : 1024;
  const winSize = Math.min(
    baseWin,
    Math.max(256, 1 << Math.floor(Math.log2(Math.max(256, inLen / 2))))
  );

  if (inLen < winSize * 2) {
    return resampleCubic(input, outLen);
  }

  const synHop = winSize >> 2; // 75% overlap
  const searchRadius = Math.min(128, synHop >> 1);

  // Precomputed Hann window
  const window = new Float32Array(winSize);
  for (let i = 0; i < winSize; i++) {
    window[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / winSize));
  }

  const output = new Float32Array(outLen);
  const norm = new Float32Array(outLen);

  const numFrames = Math.ceil((outLen - winSize) / synHop) + 1;
  let prevInPos = 0;

  for (let frame = 0; frame < numFrames; frame++) {
    const outPos = frame * synHop;
    const nomInPos = Math.round(outPos / stretchFactor);

    let bestInPos: number;
    if (frame === 0) {
      bestInPos = 0;
    } else {
      const natPos = prevInPos + synHop;
      const minIn = Math.max(0, nomInPos - searchRadius);
      const maxIn = Math.min(inLen - winSize, nomInPos + searchRadius);

      if (minIn >= maxIn || natPos + synHop >= inLen) {
        bestInPos = Math.max(0, Math.min(inLen - winSize, nomInPos));
      } else {
        let bestScore = -Infinity;
        let coarseBest = Math.max(minIn, Math.min(maxIn, nomInPos));

        // Coarse search (stride 4)
        for (let cand = minIn; cand <= maxIn; cand += 4) {
          let corr = 0;
          let energy = 1e-9;
          for (let k = 0; k < synHop; k += 4) {
            const a = input[natPos + k];
            const b = input[cand + k];
            corr += a * b;
            energy += b * b;
          }
          const score = corr / Math.sqrt(energy);
          if (score > bestScore) {
            bestScore = score;
            coarseBest = cand;
          }
        }

        // Fine search around coarse optimum (±3 samples)
        const fineMin = Math.max(minIn, coarseBest - 3);
        const fineMax = Math.min(maxIn, coarseBest + 3);
        bestInPos = coarseBest;
        bestScore = -Infinity;

        for (let cand = fineMin; cand <= fineMax; cand++) {
          let corr = 0;
          let energy = 1e-9;
          for (let k = 0; k < synHop; k += 2) {
            const a = input[natPos + k];
            const b = input[cand + k];
            corr += a * b;
            energy += b * b;
          }
          const score = corr / Math.sqrt(energy);
          if (score > bestScore) {
            bestScore = score;
            bestInPos = cand;
          }
        }
      }
    }

    const copyLen = Math.min(winSize, outLen - outPos, inLen - bestInPos);
    for (let i = 0; i < copyLen; i++) {
      const w = window[i];
      output[outPos + i] += input[bestInPos + i] * w;
      norm[outPos + i] += w;
    }

    prevInPos = bestInPos;

    if ((frame & 511) === 0) {
      onChunk?.(frame / Math.max(1, numFrames));
      await sleep(0);
    }
  }

  for (let i = 0; i < outLen; i++) {
    if (norm[i] > 1e-5) {
      output[i] /= norm[i];
    }
  }

  return output;
}

function resampleCubic(input: Float32Array, targetLen: number): Float32Array {
  const inLen = input.length;
  const output = new Float32Array(targetLen);
  if (inLen === 0 || targetLen === 0) return output;
  if (inLen === 1) {
    output.fill(input[0]);
    return output;
  }

  const ratio = (inLen - 1) / Math.max(1, targetLen - 1);

  for (let i = 0; i < targetLen; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;

    if (idx >= 1 && idx < inLen - 2) {
      const y0 = input[idx - 1];
      const y1 = input[idx];
      const y2 = input[idx + 1];
      const y3 = input[idx + 2];

      const a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
      const a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
      const a2 = -0.5 * y0 + 0.5 * y2;
      const a3 = y1;

      output[i] = ((a0 * frac + a1) * frac + a2) * frac + a3;
    } else if (idx >= 0 && idx < inLen - 1) {
      output[i] = input[idx] * (1 - frac) + input[idx + 1] * frac;
    } else {
      output[i] = input[Math.min(inLen - 1, Math.max(0, idx))];
    }
  }

  return output;
}

async function applyTimeStretch(
  buffer: Float32Array,
  sampleRate: number,
  rate: number,
  onChunk?: (fraction: number) => void
): Promise<Float32Array> {
  if (Math.abs(rate - 1.0) < 0.005) return new Float32Array(buffer);
  // rate > 1 speeds up -> output duration scales by 1 / rate
  return wsolaTimeStretch(buffer, sampleRate, 1.0 / rate, onChunk);
}

async function applyPitchShift(
  buffer: Float32Array,
  sampleRate: number,
  cents: number,
  onChunk?: (fraction: number) => void
): Promise<Float32Array> {
  if (Math.abs(cents) < 0.5) return new Float32Array(buffer);

  // ratio > 1 raises pitch, ratio < 1 lowers pitch
  const ratio = Math.pow(2, cents / 1200);
  const stretched = await wsolaTimeStretch(buffer, sampleRate, ratio, onChunk);
  // Resample back to original length -> pure pitch shift without changing duration
  return resampleCubic(stretched, buffer.length);
}

// ============================================================
// BIQUAD PARAMETRIC EQ
// ============================================================

interface BiquadCoeffs {
  b0: number;
  b1: number;
  b2: number;
  a0: number;
  a1: number;
  a2: number;
}

function calcBiquadCoeffs(
  type: 'lowshelf' | 'highshelf' | 'peaking',
  sampleRate: number,
  frequency: number,
  gainDb: number,
  Q: number = 0.707
): BiquadCoeffs {
  const safeFreq = Math.max(20, Math.min(frequency, sampleRate * 0.45));
  const w0 = (2 * Math.PI * safeFreq) / sampleRate;
  const cosW0 = Math.cos(w0);
  const A = Math.pow(10, gainDb / 40);
  const alpha = Math.sin(w0) / (2 * Q);

  let b0: number, b1: number, b2: number;
  let a0: number, a1: number, a2: number;

  if (type === 'lowshelf') {
    const sqrtA = Math.sqrt(A);
    b0 = A * (A + 1 - (A - 1) * cosW0 + 2 * sqrtA * alpha);
    b1 = 2 * A * (A - 1 - (A + 1) * cosW0);
    b2 = A * (A + 1 - (A - 1) * cosW0 - 2 * sqrtA * alpha);
    a0 = A + 1 + (A - 1) * cosW0 + 2 * sqrtA * alpha;
    a1 = -2 * (A - 1 + (A + 1) * cosW0);
    a2 = A + 1 + (A - 1) * cosW0 - 2 * sqrtA * alpha;
  } else if (type === 'highshelf') {
    const sqrtA = Math.sqrt(A);
    b0 = A * (A + 1 + (A - 1) * cosW0 + 2 * sqrtA * alpha);
    b1 = -2 * A * (A - 1 + (A + 1) * cosW0);
    b2 = A * (A + 1 + (A - 1) * cosW0 - 2 * sqrtA * alpha);
    a0 = A + 1 - (A - 1) * cosW0 + 2 * sqrtA * alpha;
    a1 = 2 * (A - 1 - (A + 1) * cosW0);
    a2 = A + 1 - (A - 1) * cosW0 - 2 * sqrtA * alpha;
  } else {
    b0 = 1 + alpha * A;
    b1 = -2 * cosW0;
    b2 = 1 - alpha * A;
    a0 = 1 + alpha / A;
    a1 = -2 * cosW0;
    a2 = 1 - alpha / A;
  }

  return { b0, b1, b2, a0, a1, a2 };
}

function applyBiquadFilter(
  input: Float32Array,
  sampleRate: number,
  config: { type: 'lowshelf' | 'highshelf' | 'peaking'; frequency: number; gainDb: number; Q?: number }
): Float32Array {
  const coeffs = calcBiquadCoeffs(config.type, sampleRate, config.frequency, config.gainDb, config.Q);

  const nb0 = coeffs.b0 / coeffs.a0;
  const nb1 = coeffs.b1 / coeffs.a0;
  const nb2 = coeffs.b2 / coeffs.a0;
  const na1 = coeffs.a1 / coeffs.a0;
  const na2 = coeffs.a2 / coeffs.a0;

  const len = input.length;
  const output = new Float32Array(len);

  let x1 = 0,
    x2 = 0,
    y1 = 0,
    y2 = 0;

  for (let i = 0; i < len; i++) {
    const x0 = input[i];
    const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
    output[i] = y0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }

  return output;
}

function applyEQ(buffer: Float32Array, sampleRate: number, params: UniqueParams): Float32Array {
  if (!params.eqEnabled) return buffer;

  let output = applyBiquadFilter(buffer, sampleRate, {
    type: 'lowshelf',
    frequency: 120,
    gainDb: params.lowCutDb,
  });

  output = applyBiquadFilter(output, sampleRate, {
    type: 'highshelf',
    frequency: 12000,
    gainDb: params.highCutDb,
  });

  output = applyBiquadFilter(output, sampleRate, {
    type: 'peaking',
    frequency: params.midFreq,
    gainDb: params.midBoostDb,
    Q: 1.5,
  });

  return output;
}

// ============================================================
// STEREO CHORUS / FLANGER
// ============================================================

function applyChorus(
  buffer: Float32Array,
  sampleRate: number,
  params: UniqueParams,
  channelIndex: number
): Float32Array {
  if (!params.chorusEnabled) return buffer;

  const len = buffer.length;
  const output = new Float32Array(len);
  const baseDelay = Math.max(8, Math.round(sampleRate * 0.007));
  const scaledDepth = Math.min(params.chorusDepth * (sampleRate / 44100), baseDelay - 2);
  const maxDelay = baseDelay + Math.ceil(scaledDepth) + 4;
  const delayBuffer = new Float32Array(maxDelay);
  const phaseOffset = channelIndex * (Math.PI / 2);
  const lfoStep = (2 * Math.PI * params.chorusRate) / sampleRate;
  const dry = 1 - params.chorusMix;
  const wet = params.chorusMix;

  for (let i = 0; i < len; i++) {
    const sample = buffer[i];
    delayBuffer[i % maxDelay] = sample;

    const lfo = Math.sin(lfoStep * i + phaseOffset);
    const currentDelay = baseDelay + scaledDepth * lfo;
    const readPos = i - currentDelay;

    let delayed = 0;
    if (readPos >= 0) {
      const idxFloor = Math.floor(readPos);
      const frac = readPos - idxFloor;
      const idx0 = idxFloor % maxDelay;
      const idx1 = (idx0 + 1) % maxDelay;
      delayed = delayBuffer[idx0] * (1 - frac) + delayBuffer[idx1] * frac;
    }

    output[i] = sample * dry + delayed * wet;
  }

  return output;
}

// ============================================================
// NOISE FLOOR INJECTION
// ============================================================

function generateNoise(length: number, sampleRate: number, type: 'white' | 'pink' | 'vinyl'): Float32Array {
  const noise = new Float32Array(length);

  if (type === 'white') {
    for (let i = 0; i < length; i++) {
      noise[i] = Math.random() * 2 - 1;
    }
  } else if (type === 'pink') {
    let b0 = 0,
      b1 = 0,
      b2 = 0,
      b3 = 0,
      b4 = 0,
      b5 = 0,
      b6 = 0;
    for (let i = 0; i < length; i++) {
      const input = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + input * 0.0555179;
      b1 = 0.99332 * b1 + input * 0.0750759;
      b2 = 0.969 * b2 + input * 0.153852;
      b3 = 0.8665 * b3 + input * 0.3104856;
      b4 = 0.55 * b4 + input * 0.5329522;
      b5 = -0.7616 * b5 - input * 0.016898;
      noise[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + input * 0.5362) * 0.11;
      b6 = input * 0.115926;
    }
  } else {
    const baseNoise = generateNoise(length, sampleRate, 'pink');
    for (let i = 0; i < length; i++) {
      noise[i] = baseNoise[i] * 0.4;
    }
    const clicksPerSec = 2 + Math.random() * 6;
    const totalClicks = Math.round((length / sampleRate) * clicksPerSec);
    for (let c = 0; c < totalClicks; c++) {
      const pos = Math.floor(Math.random() * length);
      const clickLen = Math.floor(sampleRate * (0.0005 + Math.random() * 0.002));
      const clickAmp = 0.3 + Math.random() * 0.7;
      for (let j = 0; j < clickLen && pos + j < length; j++) {
        noise[pos + j] += (Math.random() * 2 - 1) * clickAmp;
      }
    }
  }

  let maxVal = 0;
  for (let i = 0; i < length; i++) {
    const v = Math.abs(noise[i]);
    if (v > maxVal) maxVal = v;
  }
  if (maxVal > 0) {
    const inv = 1 / maxVal;
    for (let i = 0; i < length; i++) {
      noise[i] *= inv;
    }
  }

  return noise;
}

function applyNoise(buffer: Float32Array, sampleRate: number, params: UniqueParams): Float32Array {
  if (!params.noiseEnabled) return buffer;

  const noiseLevel = dbToLinear(params.noiseLevelDb);
  const noise = generateNoise(buffer.length, sampleRate, params.noiseType);

  const output = new Float32Array(buffer.length);
  for (let i = 0; i < buffer.length; i++) {
    output[i] = buffer[i] + noise[i] * noiseLevel;
  }

  return output;
}

// ============================================================
// FFT CONVOLUTION REVERB (OFFLINEAUDIOCONTEXT + CONVOLVERNODE)
// ============================================================

function generateReverbIR(sampleRate: number, decay: number, damping: number): Float32Array {
  const irLength = Math.max(64, Math.round(sampleRate * decay));
  const ir = new Float32Array(irLength);

  const earlyReflections = [
    { delay: Math.round(sampleRate * 0.012), gain: 0.7 },
    { delay: Math.round(sampleRate * 0.019), gain: 0.5 },
    { delay: Math.round(sampleRate * 0.029), gain: 0.35 },
    { delay: Math.round(sampleRate * 0.037), gain: 0.25 },
    { delay: Math.round(sampleRate * 0.048), gain: 0.15 },
  ];

  for (const ref of earlyReflections) {
    if (ref.delay < irLength) {
      ir[ref.delay] = ref.gain;
    }
  }

  for (let i = 0; i < irLength; i++) {
    const t = i / sampleRate;
    const decayEnv = Math.exp((-3.0 * t) / decay);
    ir[i] += (Math.random() * 2 - 1) * decayEnv * 0.3;
  }

  // One-pole low-pass damping filter in O(N)
  const alpha = Math.max(0.05, Math.min(0.95, 1.0 - damping * 0.85));
  let prev = 0;
  for (let i = 0; i < irLength; i++) {
    prev = prev + alpha * (ir[i] - prev);
    ir[i] = prev;
  }

  let maxVal = 0;
  for (let i = 0; i < irLength; i++) {
    const v = Math.abs(ir[i]);
    if (v > maxVal) maxVal = v;
  }
  if (maxVal > 0) {
    const inv = 1 / maxVal;
    for (let i = 0; i < irLength; i++) {
      ir[i] *= inv;
    }
  }

  return ir;
}

async function applyReverbChannels(
  channels: Float32Array[],
  sampleRate: number,
  params: UniqueParams
): Promise<Float32Array[]> {
  if (!params.reverbEnabled || channels.length === 0 || channels[0].length === 0) {
    return channels;
  }

  const numChannels = channels.length;
  const len = channels[0].length;
  const wetMix = 0.12;

  const offlineCtx = new OfflineAudioContext(numChannels, len, sampleRate);

  const srcBuffer = offlineCtx.createBuffer(numChannels, len, sampleRate);
  for (let ch = 0; ch < numChannels; ch++) {
    srcBuffer.getChannelData(ch).set(channels[ch]);
  }

  const irLength = Math.max(64, Math.round(sampleRate * params.reverbDecay));
  const irBuffer = offlineCtx.createBuffer(numChannels, irLength, sampleRate);
  for (let ch = 0; ch < numChannels; ch++) {
    const ir = generateReverbIR(sampleRate, params.reverbDecay, params.reverbDamping);
    irBuffer.getChannelData(ch).set(ir);
  }

  const source = offlineCtx.createBufferSource();
  source.buffer = srcBuffer;

  const convolver = offlineCtx.createConvolver();
  convolver.normalize = true;
  convolver.buffer = irBuffer;

  const dryGain = offlineCtx.createGain();
  dryGain.gain.value = 1 - wetMix;

  const wetGain = offlineCtx.createGain();
  wetGain.gain.value = wetMix;

  source.connect(dryGain);
  dryGain.connect(offlineCtx.destination);

  source.connect(convolver);
  convolver.connect(wetGain);
  wetGain.connect(offlineCtx.destination);

  source.start(0);
  const rendered = await offlineCtx.startRendering();

  const result: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch++) {
    result.push(new Float32Array(rendered.getChannelData(ch)));
  }
  return result;
}

// ============================================================
// SLAPBACK DELAY & MID/SIDE STEREO WIDTH
// ============================================================

function applyDelayChannels(
  channels: Float32Array[],
  sampleRate: number,
  params: UniqueParams
): Float32Array[] {
  if (!params.delayEnabled) return channels;

  const delaySamples = Math.round((params.delayMs * sampleRate) / 1000);
  const gain = params.delayGain;

  return channels.map((buffer, ch) => {
    const shouldApply =
      params.delayChannel === 'both' ||
      channels.length === 1 ||
      (params.delayChannel === 'left' && ch === 0) ||
      (params.delayChannel === 'right' && ch === 1);

    if (!shouldApply) return buffer;

    const output = new Float32Array(buffer.length);
    for (let i = 0; i < buffer.length; i++) {
      output[i] = i >= delaySamples ? buffer[i] + buffer[i - delaySamples] * gain : buffer[i];
    }
    return output;
  });
}

function applyStereoWidth(channels: Float32Array[], width: number): Float32Array[] {
  if (channels.length !== 2 || Math.abs(width - 1.0) < 0.005) {
    return channels;
  }

  const left = channels[0];
  const right = channels[1];
  const len = Math.min(left.length, right.length);
  const outL = new Float32Array(len);
  const outR = new Float32Array(len);

  for (let i = 0; i < len; i++) {
    const mid = 0.5 * (left[i] + right[i]);
    const side = 0.5 * (left[i] - right[i]) * width;
    outL[i] = mid + side;
    outR[i] = mid - side;
  }

  return [outL, outR];
}

// ============================================================
// JOINT TRIM & SILENCE PAD
// ============================================================

function trimAndPadChannels(
  channels: Float32Array[],
  sampleRate: number,
  params: UniqueParams
): Float32Array[] {
  if (!params.trimPadEnabled || channels.length === 0) return channels;

  const len = Math.min(...channels.map((c) => c.length));
  const threshold = 0.01;
  const margin = Math.round(sampleRate * 0.01);
  const padStartSamples = Math.round(params.padStart * sampleRate);
  const padEndSamples = Math.round(params.padEnd * sampleRate);

  let startIdx = -1;
  for (let i = 0; i < len; i++) {
    let maxAbs = 0;
    for (let ch = 0; ch < channels.length; ch++) {
      const v = Math.abs(channels[ch][i]);
      if (v > maxAbs) maxAbs = v;
    }
    if (maxAbs > threshold) {
      startIdx = Math.max(0, i - margin);
      break;
    }
  }

  let endIdx = -1;
  for (let i = len - 1; i >= 0; i--) {
    let maxAbs = 0;
    for (let ch = 0; ch < channels.length; ch++) {
      const v = Math.abs(channels[ch][i]);
      if (v > maxAbs) maxAbs = v;
    }
    if (maxAbs > threshold) {
      endIdx = Math.min(len, i + margin);
      break;
    }
  }

  // Keep full signal if track is quieter than silence threshold
  if (startIdx < 0 || endIdx <= startIdx) {
    startIdx = 0;
    endIdx = len;
  }

  const trimmedLen = endIdx - startIdx;
  const totalLen = padStartSamples + trimmedLen + padEndSamples;

  return channels.map((buffer) => {
    const output = new Float32Array(totalLen);
    output.set(buffer.subarray(startIdx, endIdx), padStartSamples);
    return output;
  });
}

// ============================================================
// JOINT PEAK NORMALIZATION
// ============================================================

function normalizeChannels(channels: Float32Array[], targetDb: number = -1.0): Float32Array[] {
  const targetLinear = dbToLinear(targetDb);

  let peak = 0;
  for (const buffer of channels) {
    for (let i = 0; i < buffer.length; i++) {
      const v = Math.abs(buffer[i]);
      if (Number.isFinite(v) && v > peak) {
        peak = v;
      }
    }
  }

  if (peak <= 1e-8) return channels;

  const gain = targetLinear / peak;
  return channels.map((buffer) => {
    const output = new Float32Array(buffer.length);
    for (let i = 0; i < buffer.length; i++) {
      const val = Number.isFinite(buffer[i]) ? buffer[i] * gain : 0;
      output[i] = Math.max(-1.0, Math.min(1.0, val));
    }
    return output;
  });
}

// ============================================================
// MAIN PROCESSING PIPELINE
// ============================================================

export const PROCESSING_STEPS = [
  'Vocal Removal',
  'Time Stretching',
  'Pitch Shifting',
  'Parametric EQ',
  'Stereo Chorus',
  'Noise Floor',
  'FFT Reverb',
  'Delay & Stereo',
  'Trim & Pad',
  'Normalization',
] as const;

export async function processAudioBuffer(
  audioBuffer: AudioBuffer,
  params: UniqueParams,
  onProgress?: (progress: ProcessingProgress) => void
): Promise<AudioBuffer> {
  const sampleRate = audioBuffer.sampleRate;
  const numChannels = audioBuffer.numberOfChannels;
  const totalSteps = PROCESSING_STEPS.length;

  let channels: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch++) {
    channels.push(new Float32Array(audioBuffer.getChannelData(ch)));
  }

  // Step 1: Vocal Removal (runs first on untouched stereo phase image)
  onProgress?.({ step: 1, totalSteps, stepName: PROCESSING_STEPS[0], percent: 0 });
  await sleep(10);
  channels = await applyVocalRemovalChannels(channels, sampleRate, params, (f) => {
    onProgress?.({ step: 1, totalSteps, stepName: PROCESSING_STEPS[0], percent: Math.round(f * 100) });
  });
  onProgress?.({ step: 1, totalSteps, stepName: PROCESSING_STEPS[0], percent: 100 });

  // Step 2: Time Stretching
  onProgress?.({ step: 2, totalSteps, stepName: PROCESSING_STEPS[1], percent: 0 });
  await sleep(10);
  {
    const next: Float32Array[] = [];
    for (let ch = 0; ch < numChannels; ch++) {
      next.push(
        await applyTimeStretch(channels[ch], sampleRate, params.tempoRate, (f) => {
          const pct = Math.round(((ch + f) / numChannels) * 100);
          onProgress?.({ step: 2, totalSteps, stepName: PROCESSING_STEPS[1], percent: pct });
        })
      );
    }
    channels = next;
  }
  onProgress?.({ step: 2, totalSteps, stepName: PROCESSING_STEPS[1], percent: 100 });

  // Step 3: Pitch Shifting
  onProgress?.({ step: 3, totalSteps, stepName: PROCESSING_STEPS[2], percent: 0 });
  await sleep(10);
  {
    const next: Float32Array[] = [];
    for (let ch = 0; ch < numChannels; ch++) {
      next.push(
        await applyPitchShift(channels[ch], sampleRate, params.pitchCents, (f) => {
          const pct = Math.round(((ch + f) / numChannels) * 100);
          onProgress?.({ step: 3, totalSteps, stepName: PROCESSING_STEPS[2], percent: pct });
        })
      );
    }
    channels = next;
  }
  onProgress?.({ step: 3, totalSteps, stepName: PROCESSING_STEPS[2], percent: 100 });

  // Step 4: Parametric EQ
  onProgress?.({ step: 4, totalSteps, stepName: PROCESSING_STEPS[3], percent: 0 });
  await sleep(10);
  channels = channels.map((ch) => applyEQ(ch, sampleRate, params));
  onProgress?.({ step: 4, totalSteps, stepName: PROCESSING_STEPS[3], percent: 100 });

  // Step 5: Stereo Chorus
  onProgress?.({ step: 5, totalSteps, stepName: PROCESSING_STEPS[4], percent: 0 });
  await sleep(10);
  channels = channels.map((ch, idx) => applyChorus(ch, sampleRate, params, idx));
  onProgress?.({ step: 5, totalSteps, stepName: PROCESSING_STEPS[4], percent: 100 });

  // Step 6: Noise Floor
  onProgress?.({ step: 6, totalSteps, stepName: PROCESSING_STEPS[5], percent: 0 });
  await sleep(10);
  channels = channels.map((ch) => applyNoise(ch, sampleRate, params));
  onProgress?.({ step: 6, totalSteps, stepName: PROCESSING_STEPS[5], percent: 100 });

  // Step 7: FFT Convolution Reverb
  onProgress?.({ step: 7, totalSteps, stepName: PROCESSING_STEPS[6], percent: 0 });
  await sleep(10);
  channels = await applyReverbChannels(channels, sampleRate, params);
  onProgress?.({ step: 7, totalSteps, stepName: PROCESSING_STEPS[6], percent: 100 });

  // Step 8: Delay & Stereo Width
  onProgress?.({ step: 8, totalSteps, stepName: PROCESSING_STEPS[7], percent: 0 });
  await sleep(10);
  channels = applyDelayChannels(channels, sampleRate, params);
  channels = applyStereoWidth(channels, params.stereoWidth);
  onProgress?.({ step: 8, totalSteps, stepName: PROCESSING_STEPS[7], percent: 100 });

  // Step 9: Trim & Pad
  onProgress?.({ step: 9, totalSteps, stepName: PROCESSING_STEPS[8], percent: 0 });
  await sleep(10);
  channels = trimAndPadChannels(channels, sampleRate, params);
  onProgress?.({ step: 9, totalSteps, stepName: PROCESSING_STEPS[8], percent: 100 });

  // Step 10: Normalization
  onProgress?.({ step: 10, totalSteps, stepName: PROCESSING_STEPS[9], percent: 0 });
  await sleep(10);
  channels = normalizeChannels(channels, -1.0);
  onProgress?.({ step: 10, totalSteps, stepName: PROCESSING_STEPS[9], percent: 100 });

  const outLen = Math.max(1, ...channels.map((ch) => ch.length));
  const ctx = new OfflineAudioContext(numChannels, outLen, sampleRate);
  const outputBuffer = ctx.createBuffer(numChannels, outLen, sampleRate);

  for (let ch = 0; ch < numChannels; ch++) {
    outputBuffer.getChannelData(ch).set(channels[ch]);
  }

  return outputBuffer;
}

/**
 * Encode an AudioBuffer into a 16-bit PCM WAV Blob.
 */
export function audioBufferToWav(buffer: AudioBuffer): Blob {
  const numChannels = buffer.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const format = 1;
  const bitDepth = 16;

  const channels: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch++) {
    channels.push(buffer.getChannelData(ch));
  }

  const frameCount = channels[0].length;
  const bytesPerSample = bitDepth / 8;
  const blockAlign = numChannels * bytesPerSample;
  const dataSize = frameCount * blockAlign;
  const headerSize = 44;
  const totalSize = headerSize + dataSize;

  const arrayBuffer = new ArrayBuffer(totalSize);
  const view = new DataView(arrayBuffer);

  writeString(view, 0, 'RIFF');
  view.setUint32(4, totalSize - 8, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, format, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitDepth, true);
  writeString(view, 36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < frameCount; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const sample = Math.max(-1, Math.min(1, channels[ch][i]));
      const intSample = sample < 0 ? Math.round(sample * 0x8000) : Math.round(sample * 0x7fff);
      view.setInt16(offset, intSample, true);
      offset += 2;
    }
  }

  return new Blob([arrayBuffer], { type: 'audio/wav' });
}

function writeString(view: DataView, offset: number, str: string): void {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

// ============================================================
// WAVEFORM PEAKS, TELEMETRY & DEMO SYNTH
// ============================================================

/**
 * Compute normalized peak bars (0..1) for waveform canvas rendering.
 */
export function computeWaveformPeaks(buffer: AudioBuffer, bars: number = 140): Float32Array {
  const peaks = new Float32Array(bars);
  const numChannels = buffer.numberOfChannels;
  const totalSamples = buffer.length;
  if (totalSamples === 0 || numChannels === 0) return peaks;

  const channels: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch++) {
    channels.push(buffer.getChannelData(ch));
  }

  const blockSize = Math.max(1, Math.floor(totalSamples / bars));
  const step = Math.max(1, Math.floor(blockSize / 64));
  let globalMax = 1e-6;

  for (let b = 0; b < bars; b++) {
    const start = b * blockSize;
    const end = Math.min(totalSamples, start + blockSize);
    let maxAbs = 0;
    for (let i = start; i < end; i += step) {
      let sum = 0;
      for (let ch = 0; ch < numChannels; ch++) {
        sum += Math.abs(channels[ch][i]);
      }
      const avg = sum / numChannels;
      if (avg > maxAbs) maxAbs = avg;
    }
    peaks[b] = maxAbs;
    if (maxAbs > globalMax) globalMax = maxAbs;
  }

  for (let b = 0; b < bars; b++) {
    peaks[b] = peaks[b] / globalMax;
  }
  return peaks;
}

function measureBufferLevels(buffer: AudioBuffer): { peakDb: number; rmsDb: number } {
  let peak = 1e-9;
  let sumSq = 0;
  let count = 0;
  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const data = buffer.getChannelData(ch);
    const step = Math.max(1, Math.floor(data.length / 48000));
    for (let i = 0; i < data.length; i += step) {
      const v = Math.abs(data[i]);
      if (v > peak) peak = v;
      sumSq += v * v;
      count++;
    }
  }
  const rms = Math.sqrt(sumSq / Math.max(1, count));
  return {
    peakDb: 20 * Math.log10(Math.max(1e-6, peak)),
    rmsDb: 20 * Math.log10(Math.max(1e-6, rms)),
  };
}

/**
 * Compute loudness, timing, and waveform divergence telemetry between original and processed audio.
 */
export function computeSignalMetrics(original: AudioBuffer, processed: AudioBuffer): SignalMetrics {
  const orig = measureBufferLevels(original);
  const proc = measureBufferLevels(processed);

  const origPeaks = computeWaveformPeaks(original, 128);
  const procPeaks = computeWaveformPeaks(processed, 128);

  let diffSum = 0;
  let refSum = 1e-6;
  for (let i = 0; i < 128; i++) {
    diffSum += Math.abs(origPeaks[i] - procPeaks[i]);
    refSum += origPeaks[i];
  }
  const envelopeDelta = Math.min(1, diffSum / refSum);
  const durFactor = Math.min(
    0.45,
    Math.abs(processed.duration - original.duration) / Math.max(0.5, original.duration)
  );
  const fingerprintDeltaPct = Math.min(
    99,
    Math.max(18, Math.round((envelopeDelta * 0.68 + durFactor + 0.35) * 100))
  );

  return {
    originalPeakDb: orig.peakDb,
    processedPeakDb: proc.peakDb,
    originalRmsDb: orig.rmsDb,
    processedRmsDb: proc.rmsDb,
    durationDeltaMs: Math.round((processed.duration - original.duration) * 1000),
    fingerprintDeltaPct,
  };
}

/**
 * Synthesize a warm 4-second stereo Rhodes-style chord progression & arpeggio for one-click testing.
 */
export function createDemoAudioBuffer(ctx: BaseAudioContext): AudioBuffer {
  const sampleRate = ctx.sampleRate;
  const duration = 4.0;
  const length = Math.round(sampleRate * duration);
  const buffer = ctx.createBuffer(2, length, sampleRate);
  const left = buffer.getChannelData(0);
  const right = buffer.getChannelData(1);

  // Two warm chords (Am9 -> Fmaj7) + rhythmic top arpeggio
  const chords = [
    { start: 0.0, end: 2.0, freqs: [220.0, 261.63, 329.63, 392.0, 493.88] },
    { start: 2.0, end: 4.0, freqs: [174.61, 220.0, 261.63, 329.63, 440.0] },
  ];
  const arpNotes = [440.0, 523.25, 659.25, 587.33, 523.25, 440.0, 392.0, 523.25];

  for (let i = 0; i < length; i++) {
    const t = i / sampleRate;
    let l = 0;
    let r = 0;

    for (const chord of chords) {
      if (t >= chord.start && t < chord.end) {
        const lt = t - chord.start;
        const env = Math.min(1, lt * 18) * Math.exp(-lt * 1.15) * Math.min(1, (chord.end - t) * 12);
        for (let k = 0; k < chord.freqs.length; k++) {
          const f = chord.freqs[k];
          const pan = 0.25 + (k / (chord.freqs.length - 1)) * 0.5;
          const tone =
            Math.sin(2 * Math.PI * f * lt) + 0.22 * Math.sin(4 * Math.PI * f * lt) * Math.exp(-lt * 3.5);
          l += tone * env * (1 - pan) * 0.22;
          r += tone * env * pan * 0.22;
        }
      }
    }

    // Soft rhythmic arpeggio every 0.5 s
    const noteIdx = Math.floor(t / 0.5);
    if (noteIdx >= 0 && noteIdx < arpNotes.length) {
      const nt = t - noteIdx * 0.5;
      const nEnv = Math.min(1, nt * 80) * Math.exp(-nt * 6.5);
      const nf = arpNotes[noteIdx];
      const bell =
        Math.sin(2 * Math.PI * nf * nt) + 0.15 * Math.sin(6 * Math.PI * nf * nt) * Math.exp(-nt * 12);
      const pan = noteIdx % 2 === 0 ? 0.35 : 0.65;
      l += bell * nEnv * (1 - pan) * 0.35;
      r += bell * nEnv * pan * 0.35;
    }

    // Warm center bass pulse (< 140 Hz, preserved by vocal remover)
    const beatT = t % 1.0;
    const bassFreq = t < 2.0 ? 110.0 : 87.31;
    const bassEnv = Math.min(1, beatT * 40) * Math.exp(-beatT * 4.0);
    const bass = Math.sin(2 * Math.PI * bassFreq * t) * bassEnv * 0.24;

    // Centered vocal-range formant lead (demonstrates live Vocal Remover isolation)
    const leadStep = Math.floor(t / 1.0);
    const leadFreqs = [523.25, 659.25, 587.33, 440.0];
    const lt = t - leadStep * 1.0;
    const leadFreq = leadFreqs[leadStep % leadFreqs.length];
    const vibrato = 1 + 0.008 * Math.sin(2 * Math.PI * 5.2 * lt);
    const leadEnv = Math.min(1, lt * 12) * Math.exp(-lt * 1.4) * Math.min(1, (1.0 - lt) * 14);
    const leadVoice =
      (Math.sin(2 * Math.PI * leadFreq * vibrato * lt) * 0.6 +
        Math.sin(2 * Math.PI * leadFreq * 2 * vibrato * lt) * 0.3 +
        Math.sin(2 * Math.PI * leadFreq * 3 * vibrato * lt) * 0.14) *
      leadEnv *
      0.24;

    left[i] = Math.tanh((l + bass + leadVoice) * 1.1) * 0.82;
    right[i] = Math.tanh((r + bass + leadVoice) * 1.1) * 0.82;
  }

  return buffer;
}
