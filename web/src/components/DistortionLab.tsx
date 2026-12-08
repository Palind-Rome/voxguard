import { useEffect, useRef, useState } from 'react';
import { analyze, type AnalysisResult, type AudioSource, type Distortion } from '../api';
import { RangeSlider } from '../vendor/liquid-glass/controls/RangeSlider';
import { Switch } from '../vendor/liquid-glass/controls/Switch';
import './arena-lab.css';

const channels = [
  { id: 'mp3_64k', label: 'MP3 · 64 kb/s' },
  { id: 'telephony_8k', label: 'Telephone · 8 kHz' },
  { id: 'noise', label: 'Additive noise' },
] as const;

type Channel = 'none' | typeof channels[number]['id'];
type Report = { result: AnalysisResult; elapsedMs: number };

interface LabProps {
  source: AudioSource;
  baseline: AnalysisResult;
  onReport: (report: Report | null) => void;
}

export function DistortionLab({ source, baseline, onReport }: LabProps) {
  const [channel, setChannel] = useState<Channel>('none');
  const [snr, setSnr] = useState(20);
  const [altered, setAltered] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState('');
  const [glassReady, setGlassReady] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), [source, baseline]);
  useEffect(() => {
    let mounted = true;
    // The controls' canvas renderer uses a separate shared WebGL2 context.
    // Keep native, labeled controls usable while it loads or if GPU creation fails.
    import('../vendor/liquid-glass/controls/glass/runtime')
      .then(module => module.getGlassRuntime())
      .then(() => { if (mounted) setGlassReady(true); })
      .catch(() => { /* The native controls remain available. */ });
    return () => { mounted = false; };
  }, []);

  function apply(next: Channel, nextSnr: number, debounce = false) {
    pending.current?.abort();
    pending.current = null;
    setChannel(next);
    setSnr(nextSnr);
    setAltered(null);
    setError('');
    onReport(null);
    if (next === 'none') return;

    const controller = new AbortController();
    pending.current = controller;
    let distortion: Distortion = 'noise_20db';
    if (next !== 'noise') distortion = next;
    else if (nextSnr === 10) distortion = 'noise_10db';
    const run = async () => {
      try {
        const report = await analyze(source, {
          models: baseline.model_results.map(model => model.model_id),
          distortion,
          snrDb: next === 'noise' ? nextSnr : undefined,
        }, controller.signal);
        if (controller.signal.aborted) return;
        setAltered(report.result);
        onReport(report);
      } catch (cause) {
        if (!controller.signal.aborted) {
          setError(cause instanceof Error ? cause.message : 'Channel analysis failed.');
        }
      } finally {
        if (pending.current === controller) pending.current = null;
      }
    };
    if (debounce) {
      const timer = window.setTimeout(run, 250);
      controller.signal.addEventListener('abort', () => clearTimeout(timer), { once: true });
    } else {
      void run();
    }
  }

  const appliedName = channel === 'noise'
    ? `Additive noise · ${snr} dB`
    : channels.find(item => item.id === channel)?.label;
  const status = channel === 'none' ? 'Original channel'
    : error ? 'Showing original audio'
    : altered ? appliedName : `Analyzing ${appliedName}…`;

  return (
    <section className="vg-panel vg-lab" aria-labelledby="distortion-heading">
      <header className="vg-panel-head">
        <h2 id="distortion-heading">Distortion lab</h2>
        <span role="status" className="al-muted">{status}</span>
      </header>
      <div className="al-lab-body">
        <div className="al-controls" role="group" aria-label="Channel distortion">
          {channels.map(option => glassReady ? (
            <Switch key={option.id} size="sm" theme="dark" color="#75e4c3"
              label={option.label} checked={channel === option.id}
              onChange={enabled => apply(enabled ? option.id : 'none', snr)} />
          ) : (
            <label key={option.id} className="al-native-switch">
              <input type="checkbox" role="switch" checked={channel === option.id}
                onChange={event => apply(event.target.checked ? option.id : 'none', snr)} />
              {option.label}
            </label>
          ))}
        </div>
        {channel === 'noise' && (
          <div className="al-noise">
            {glassReady ? <RangeSlider min={10} max={20} step={1} value={snr} theme="dark" size="sm"
              color="#75e4c3" label="Signal-to-noise ratio (dB)"
              onChange={value => apply('noise', value, true)} /> : (
              <label className="al-native-range">Signal-to-noise ratio (dB)
                <output>{snr}</output>
                <input type="range" min={10} max={20} step={1} value={snr}
                  aria-label="Signal-to-noise ratio (dB)"
                  onChange={event => apply('noise', Number(event.target.value), true)} />
              </label>
            )}
          </div>
        )}
        {error && (
          <p role="alert" className="al-error">
            {error} <button type="button" className="vg-file-button" onClick={() => apply(channel, snr)}>Retry</button>
          </p>
        )}
        <div className="al-table-scroll">
          <table className="al-comparison">
            <caption>Confidence in each detector’s original verdict. Change is measured in percentage points.</caption>
            <thead><tr><th>Detector</th><th>Original verdict</th><th>Clean</th><th>Altered</th><th>Change</th></tr></thead>
            <tbody>
              {baseline.model_results.map(row => {
                const key = row.label === 'spoof' ? 'spoof_probability' : 'bonafide_probability';
                const clean = 100 * row[key];
                const current = altered?.model_results.find(model => model.model_id === row.model_id);
                const after = current ? 100 * current[key] : null;
                const delta = after === null ? null : Math.round((after - clean) * 10) / 10;
                return <tr key={row.model_id}>
                  <th scope="row">{row.display_name}</th><td>{row.label === 'spoof' ? 'Spoof' : 'Bona fide'}</td>
                  <td>{clean.toFixed(1)}%</td><td>{after === null ? '—' : `${after.toFixed(1)}%`}</td>
                  <td className={delta !== null && delta < 0 ? 'al-drop' : undefined}>
                    {delta === null ? '—' : `${delta > 0 ? '+' : ''}${delta.toFixed(1)} pp`}
                  </td>
                </tr>;
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
