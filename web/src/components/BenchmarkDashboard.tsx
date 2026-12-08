import { useEffect, useState } from 'react';
import { getBenchmarks } from '../api';
import type { BenchmarkSummary, FigureKey } from '../api';
import './benchmark.css';

const evaluations = {
  in_domain_table: 'In-domain',
  cross_corpus_table: 'Cross-corpus',
  robustness_table: 'Robustness',
} as const;
type Evaluation = keyof typeof evaluations;

const figures: [FigureKey, string][] = [
  ['det_curve', 'Detection error trade-off'],
  ['roc_curve', 'Receiver operating characteristic'],
  ['robustness_bars', 'Robustness degradation'],
  ['cross_corpus', 'Cross-corpus error rates'],
];

const names: Record<string, string> = {
  asvspoof2019_eval: 'ASVspoof 2019 LA',
  in_the_wild: 'In-the-Wild',
  modern_tts: 'Modern TTS',
  none: 'Clean audio',
  mp3_64k: 'MP3 · 64 kbps',
  telephony_8k: 'Telephony · 8 kHz',
  noise_20db: 'Noise · 20 dB',
  noise_10db: 'Noise · 10 dB',
};

function Figure({ title, source }: { title: string; source: string }) {
  const [failed, setFailed] = useState(false);
  let url: URL | null = null;
  try { url = new URL(source, window.location.origin); } catch { /* Invalid figure path. */ }
  const allowed = url?.origin === window.location.origin &&
    /^\/api\/benchmarks\/figures\/[\w.-]+\.png$/.test(url.pathname);
  return <figure className="vg-benchmark-figure">
    {allowed && !failed ? <a href={url!.href} target="_blank" rel="noreferrer"
      aria-label={`Open full-resolution ${title} figure`}>
      <img src={url!.href} alt={title} loading="lazy" onError={() => setFailed(true)} />
    </a> : <p>Figure unavailable</p>}
    <figcaption>{title}</figcaption>
  </figure>;
}

function value(metric: number | null | undefined, precision: number) {
  return typeof metric === 'number' && Number.isFinite(metric) ? metric.toFixed(precision) : 'N/A';
}

function BenchmarkResults({ summary }: { summary: BenchmarkSummary }) {
  const [evaluation, setEvaluation] = useState<Evaluation>('in_domain_table');
  const [model, setModel] = useState('');
  const rows = summary[evaluation] ?? [];
  const models = new Map(rows.map(row => [row.model_id, row.display_name]));
  const filtered = model ? rows.filter(row => row.model_id === model) : rows;
  const showCorpus = evaluation === 'cross_corpus_table' ||
    (evaluation === 'robustness_table' && rows.some(row => row.dataset));
  const published = figures.filter(([key]) => summary.figures?.[key]);

  return <div className="vg-benchmark-body">
    <div className="vg-benchmark-controls">
      <div role="group" aria-label="Benchmark evaluation">
        {(Object.keys(evaluations) as Evaluation[]).map(key =>
          <button type="button" key={key} aria-pressed={key === evaluation}
            onClick={() => { setEvaluation(key); setModel(''); }}>{evaluations[key]}</button>
        )}
      </div>
      <label>Model <select value={model} onChange={e => setModel(e.target.value)}>
        <option value="">All models</option>
        {[...models].map(([id, name]) => <option key={id} value={id}>{name}</option>)}
      </select></label>
    </div>
    {filtered.length ? <div className="vg-benchmark-scroll" role="region"
      aria-label={`${evaluations[evaluation]} benchmark table`} tabIndex={0}>
      <table>
        <caption>{evaluations[evaluation]} results</caption>
        <thead><tr><th scope="col">Detector</th>{showCorpus && <th scope="col">Corpus</th>}
          {evaluation === 'robustness_table' && <th scope="col">Condition</th>}
          <th scope="col">EER (%)</th><th scope="col">min t-DCF</th>
          <th scope="col">AUC-ROC</th><th scope="col">Latency (ms)</th></tr></thead>
        <tbody>{filtered.map(row => <tr key={[row.model_id, row.dataset, row.distortion].join('/')}>
          <th scope="row">{row.display_name}</th>
          {showCorpus && <td>{row.dataset ? names[row.dataset] ?? row.dataset : 'N/A'}</td>}
          {evaluation === 'robustness_table' && <td>{row.distortion ? names[row.distortion] ?? row.distortion : 'N/A'}</td>}
          <td>{value(row.eer_pct, 2)}</td><td>{value(row.min_tdcf, 3)}</td>
          <td>{value(row.auc_roc, 3)}</td><td>{value(row.latency_ms, 1)}</td>
        </tr>)}</tbody>
      </table>
    </div> : <p className="vg-benchmark-note">No {evaluations[evaluation].toLowerCase()} results have been published.</p>}
    {filtered.some(row => row.min_tdcf == null) &&
      <p className="vg-benchmark-note">min t-DCF requires ASV error rates for the evaluation set.</p>}
    {published.length ? <div className="vg-benchmark-figures">
      {published.map(([key, title]) => <Figure key={summary.figures[key]} title={title} source={summary.figures[key]!}/>)}
    </div> : <p className="vg-benchmark-note">No benchmark figures have been published.</p>}
  </div>;
}

export function BenchmarkDashboard() {
  const [summary, setSummary] = useState<BenchmarkSummary | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    getBenchmarks(controller.signal)
      .then(data => { if (!controller.signal.aborted) setSummary(data); })
      .catch(cause => {
        if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Benchmark results are unavailable.');
      });
    return () => controller.abort();
  }, [attempt]);

  return <section className="vg-panel vg-benchmark" aria-labelledby="vg-benchmark-title">
    <div className="vg-panel-head">
      <h2 id="vg-benchmark-title">Benchmark dashboard</h2>
      {summary && <span className="vg-small-label">{summary.mode === 'mock' ? 'Simulated benchmarks' : 'Measured benchmarks'}</span>}
    </div>
    {error ? <div className="vg-benchmark-message" role="alert">{error}
      <button type="button" className="vg-file-button" onClick={() => setAttempt(i => i + 1)}>Retry benchmarks</button>
    </div> : summary ? <BenchmarkResults summary={summary}/> :
      <p className="vg-benchmark-message" role="status">Loading benchmarks…</p>}
  </section>;
}
