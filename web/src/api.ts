export type Mode = 'mock' | 'live';
export type ModelId = 'mfcc_lcnn' | 'lfcc_lcnn' | 'rawnet2' | 'xlsr_aasist';
export type Distortion = 'none' | 'mp3_64k' | 'telephony_8k' | 'noise_20db' | 'noise_10db';

export interface Sample {
  id: string;
  title: string;
  description: string;
  duration_sec: number | null;
  audio_url: string;
  ground_truth_intervals: { start_sec: number; end_sec: number }[];
}

export interface Health {
  status: string;
  mode: Mode;
  device: string;
}

export interface ModelInfo {
  model_id: ModelId;
  display_name: string;
  supports_gradcam: boolean;
  checkpoint_loaded: boolean;
}

export interface BenchmarkRow {
  model_id: ModelId;
  display_name: string;
  eer_pct: number;
  min_tdcf: number | null;
  auc_roc: number;
  latency_ms: number;
  dataset?: string | null;
  distortion?: Distortion;
}

export type FigureKey = 'det_curve' | 'roc_curve' | 'robustness_bars' | 'cross_corpus';

export interface BenchmarkSummary {
  mode: Mode;
  datasets: string[];
  distortions: Distortion[];
  in_domain_table: BenchmarkRow[];
  cross_corpus_table: BenchmarkRow[];
  robustness_table: BenchmarkRow[];
  figures: Partial<Record<FigureKey, string | null>>;
}

interface Probabilities {
  label: 'bonafide' | 'spoof';
  spoof_probability: number;
  bonafide_probability: number;
}

export interface ModelResult extends Probabilities {
  model_id: ModelId;
  display_name: string;
  score_logit: number;
  latency_ms: number;
  mode: Mode;
}

export interface AnalysisResult {
  audio_meta: {
    filename: string;
    sample_rate: number;
    duration_sec: number;
    distortion_applied: Distortion;
    processed_audio_base64: string;
  };
  verdict: Probabilities & {
    primary_model_id: ModelId;
    threshold: number;
    risk_level: 'low' | 'medium' | 'high';
  };
  model_results: ModelResult[];
  explainability: {
    gradcam: {
      model_id: ModelId;
      lfcc_gradcam_base64: string;
      mfcc_spectrogram_base64: string;
      lfcc_spectrogram_base64: string;
      peak_freq_band_hz: [number, number];
      low_freq_energy_ratio: number;
      high_freq_energy_ratio: number;
      summary: string;
    } | null;
    timeline: {
      model_id: ModelId | 'lfcc_rawnet2_consensus';
      window_sec: number;
      hop_sec: number;
      segments: { start_sec: number; end_sec: number; spoof_probability: number }[];
      flagged_intervals: { start_sec: number; end_sec: number; peak_spoof_probability: number }[];
    } | null;
  };
}

export type AudioSource = { file: File } | { sampleId: string };
export interface AnalyzeOptions {
  models?: ModelId[];
  distortion?: Distortion;
  snrDb?: number;
  includeGradcam?: boolean;
  includeTimeline?: boolean;
}

async function errorMessage(response: Response): Promise<string> {
  const fallback = `The inference service returned HTTP ${response.status}.`;
  const detail: unknown = await response.json().then(body => body?.detail).catch(() => null);
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map(item => item?.msg).filter(msg => typeof msg === 'string');
    if (messages.length) return messages.join(' ');
  }
  return fallback;
}

async function request<T>(path: string, signal?: AbortSignal, body?: FormData) {
  const controller = new AbortController();
  const cancel = () => controller.abort();
  signal?.addEventListener('abort', cancel, { once: true });
  if (signal?.aborted) cancel();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    cancel();
  }, 60_000);
  const started = performance.now();
  try {
    const response = await fetch(`/api/${path}`, {
      method: body ? 'POST' : 'GET',
      body,
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await errorMessage(response));
    if (!response.headers.get('content-type')?.includes('application/json')) {
      throw new Error('The inference service did not return JSON. Check the API connection.');
    }
    const result = await response.json() as T;
    const header = response.headers.get('X-Processing-Time-Ms');
    const serverMs = header === null ? NaN : Number(header);
    const elapsedMs = Number.isFinite(serverMs) && serverMs >= 0 ? serverMs : performance.now() - started;
    return { result, elapsedMs };
  } catch (error) {
    if (timedOut) throw new Error('The inference service timed out. Please try again.');
    if (signal?.aborted) throw new DOMException('Request canceled.', 'AbortError');
    if (error instanceof TypeError) throw new Error('Cannot reach the inference service.');
    throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', cancel);
  }
}

export async function getHealth(signal?: AbortSignal) {
  return (await request<Health>('health', signal)).result;
}

export async function getSamples(signal?: AbortSignal) {
  return (await request<{ mode: Mode; samples: Sample[] }>('samples', signal)).result;
}

export async function getModels(signal?: AbortSignal) {
  return (await request<{ mode: Mode; models: ModelInfo[] }>('models', signal)).result;
}

export async function getBenchmarks(signal?: AbortSignal) {
  return (await request<BenchmarkSummary>('benchmarks', signal)).result;
}

export function analyze(source: AudioSource, options: AnalyzeOptions = {}, signal?: AbortSignal) {
  const form = new FormData();
  if ('file' in source) form.set('file', source.file);
  else form.set('sample_id', source.sampleId);
  if (options.models !== undefined) form.set('models', options.models.join(','));
  if (options.distortion !== undefined) form.set('distortion', options.distortion);
  if (options.snrDb !== undefined) form.set('snr_db', String(options.snrDb));
  if (options.includeGradcam !== undefined) form.set('include_gradcam', String(options.includeGradcam));
  if (options.includeTimeline !== undefined) form.set('include_timeline', String(options.includeTimeline));
  return request<AnalysisResult>('analyze', signal, form);
}
