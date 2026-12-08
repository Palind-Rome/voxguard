import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { analyze, getHealth, getSamples } from "./api";
import type { AnalysisResult, Mode, Sample } from "./api";
import { Microphone } from "./Microphone";
import { GlassButton } from "./vendor/liquid-glass/glass-button";
import { GlassCard } from "./vendor/liquid-glass/glass-card";

type Tab = "Upload" | "Microphone" | "Presets";
type Input =
  | { tab: "Upload" | "Microphone"; file: File }
  | { tab: "Presets"; sample: Sample };
type Report = { result: AnalysisResult; elapsedMs: number };
type Health = Awaited<ReturnType<typeof getHealth>>;

const icons = {
  Upload: <><path d="M12 15V3m-4 4 4-4 4 4"/><path d="M4 14v5a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5"/></>,
  Microphone: <><rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 11v1a7 7 0 0 0 14 0v-1m-7 8v3m-4 0h8"/></>,
  Presets: <><rect x="3" y="7" width="18" height="14" rx="2"/><path d="M7 3h10m-9 10h8m-8 4h5"/></>,
  signal: <><path d="M2 12h4l2-5 3 11 3-15 3 12 2-3h3"/></>,
  crosshair: <><circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 2v4m0 12v4M2 12h4m12 0h4"/></>,
  play: <path d="m8 5 11 7-11 7z"/>,
  chevron: <path d="m9 5 7 7-7 7"/>,
  file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 15h2l1-3 2 6 1-3h2"/></>,
};

function Icon({ name, size = 18 }: { name: keyof typeof icons; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">{icons[name]}</svg>;
}

function message(error: unknown) {
  return error instanceof Error ? error.message : "The request could not be completed.";
}

function Datum({ label, children }: { label: string; children: ReactNode }) {
  return <div className="vg-datum"><dt>{label}</dt><dd>{children}</dd></div>;
}

// The API supplies mono PCM16 WAV. Draw min/max envelopes from its actual samples.
function wavEnvelope(uri: string) {
  if (!uri.startsWith("data:audio/wav;base64,")) return "";
  try {
    const bytes = Uint8Array.from(atob(uri.slice(uri.indexOf(",") + 1)), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    let pcm = false;
    for (let p = 12; p + 8 <= view.byteLength;) {
      const tag = view.getUint32(p);
      const length = view.getUint32(p + 4, true);
      const start = p + 8;
      if (length > view.byteLength - start) break;
      if (tag === 0x666d7420 && length >= 16) {
        pcm = view.getUint16(start, true) === 1 && view.getUint16(start + 2, true) === 1 && view.getUint16(start + 14, true) === 16;
      }
      if (tag === 0x64617461 && pcm) {
        const samples = Math.floor(length / 2);
        const bars = Math.min(260, samples);
        const segments = [];
        for (let b = 0; b < bars; b++) {
          let low = 0, high = 0;
          for (let i = Math.floor(b * samples / bars); i < Math.floor((b + 1) * samples / bars); i++) {
            const v = view.getInt16(start + i * 2, true);
            low = Math.min(low, v);
            high = Math.max(high, v);
          }
          const x = ((b + 0.5) * 520 / bars).toFixed(2);
          segments.push(`M${x},${(51 - 49 * high / 32768).toFixed(2)}V${(51 - 49 * low / 32768).toFixed(2)}`);
        }
        return segments.join("");
      }
      p = start + length + length % 2;
    }
  } catch { /* Keep native playback available if a live engine returns another WAV encoding. */ }
  return "";
}

function SignalPreview({ source, report, busy }: { source: Input | null; report: Report | null; busy: boolean }) {
  const [objectUrl, setObjectUrl] = useState<{ file: File; url: string } | null>(null);
  const file = source && "file" in source ? source.file : null;
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setObjectUrl({ file, url });
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const meta = report?.result.audio_meta;
  const playback = meta?.processed_audio_base64 ?? (source?.tab === "Presets" ? source.sample.audio_url : file && objectUrl?.file === file ? objectUrl.url : undefined);
  const duration = meta?.duration_sec ?? (source?.tab === "Presets" ? source.sample.duration_sec : undefined);
  const envelope = useMemo(() => meta ? wavEnvelope(meta.processed_audio_base64) : "", [meta]);
  const name = meta?.filename ?? (source?.tab === "Presets" ? source.sample.title : file?.name);
  return <section className="vg-panel vg-preview" aria-labelledby="signal-heading">
    <div className="vg-panel-head"><h2 id="signal-heading"><Icon name="signal"/>Signal preview</h2><span className="vg-small-label">{meta ? "Processed audio" : source ? "Source audio" : "No input"}</span></div>
    <div className="vg-preview-body">
      <div className="vg-scope">
        <div className="vg-scope-caption"><span>AMPLITUDE</span><span>±1.0</span></div>
        {envelope ? <svg className="vg-wave" viewBox="0 0 520 102" preserveAspectRatio="none" role="img" aria-label="Processed audio waveform"><path d="M0 51H520" stroke="currentColor" opacity=".32"/><path d={envelope} stroke="currentColor" strokeWidth="1.6" fill="none"/></svg> :
          <div className="vg-scope-idle"><Icon name="crosshair" size={32}/><span>{busy ? "Processing signal" : source ? "Awaiting analysis" : "Waiting for audio"}</span></div>}
        <div className="vg-time-axis"><span>0.00 s</span><span>{duration != null ? `${duration.toFixed(2)} s` : "— s"}</span></div>
      </div>
      {playback && <audio key={playback.slice(0, 80) + name} src={playback} controls preload="metadata" aria-label="Audio preview"/>}
      <dl className="vg-source-meta">
        <Datum label="File">{name ?? "—"}</Datum>
        <Datum label="Duration">{duration != null ? `${duration.toFixed(2)} s` : "—"}</Datum>
        <Datum label="Sample rate">{meta ? `${(meta.sample_rate / 1000).toLocaleString("en-US")} kHz` : "—"}</Datum>
      </dl>
    </div>
  </section>;
}

function VerdictHud({ report, mode, busy }: { report: Report | null; mode?: Mode; busy: boolean }) {
  const verdict = report?.result.verdict;
  const spoof = verdict?.label === "spoof";
  const label = verdict ? (spoof ? "Spoof" : "Bona fide") : busy ? "Analyzing" : "Awaiting audio";
  const confidence = verdict && (spoof ? verdict.spoof_probability : verdict.bonafide_probability);
  return <aside className="vg-hud-wrap" aria-label="Analysis verdict" aria-live="polite">
    <GlassCard material="tinted" className="vg-hud rounded-2xl">
      <div className="vg-verdict"><span className={`vg-indicator ${spoof ? "vg-indicator-warn" : ""}`}><Icon name="crosshair" size={27}/></span><div><div className="vg-kicker">Primary verdict</div><strong>{label}</strong></div></div>
      <dl className="vg-readouts">
        <Datum label="Confidence">{confidence == null ? "—" : `${(confidence * 100).toFixed(1)}%`}</Datum>
        <Datum label="Risk level">{verdict?.risk_level ?? "—"}</Datum>
        <Datum label="Mode">{(report?.result.model_results[0]?.mode ?? mode)?.toUpperCase() ?? "—"}</Datum>
        <Datum label="Processing">{report ? `${Math.round(report.elapsedMs)} ms` : "—"}</Datum>
      </dl>
    </GlassCard>
  </aside>;
}

export default function App() {
  const [tab, setTab] = useState<Tab>("Upload");
  const [source, setSource] = useState<Input | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [samples, setSamples] = useState<Sample[] | null>(null);
  const [sampleError, setSampleError] = useState("");
  const [connectionAttempt, setConnectionAttempt] = useState(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const picker = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const request = new AbortController();
    setOffline(false);
    setSampleError("");
    getHealth(request.signal).then(value => { if (!request.signal.aborted) setHealth(value); })
      .catch(() => { if (!request.signal.aborted) { setOffline(true); setHealth(null); } });
    getSamples(request.signal).then(value => { if (!request.signal.aborted) setSamples(value.samples); })
      .catch(e => { if (!request.signal.aborted) setSampleError(message(e)); });
    return () => request.abort();
  }, [connectionAttempt]);
  useEffect(() => () => controller.current?.abort(), []);

  function cancel() {
    controller.current?.abort();
    controller.current = null;
    setBusy(false);
  }
  function reset() {
    cancel();
    setReport(null);
    setSource(null);
    setError("");
    setDragging(false);
  }
  async function run(input: Input) {
    cancel();
    setSource(input);
    setReport(null);
    setError("");
    if ("file" in input) {
      const file = input.file;
      if (!/\.(wav|flac|mp3|ogg|webm)$/i.test(file.name)) { setError("Choose a WAV, FLAC, MP3, Ogg or WebM audio file."); return; }
      if (!file.size || file.size > 20 * 1024 * 1024) { setError("Choose a nonempty audio file up to 20 MiB."); return; }
    }
    const request = new AbortController();
    controller.current = request;
    setBusy(true);
    try {
      const result = await analyze("file" in input ? { file: input.file } : { sampleId: input.sample.id }, {}, request.signal);
      if (!request.signal.aborted) setReport(result);
    } catch (e) {
      if (!request.signal.aborted) setError(message(e));
    } finally {
      if (controller.current === request) { setBusy(false); controller.current = null; }
    }
  }

  return <div className="vg-studio">
    <header className="vg-top"><div className="vg-top-inner">
      <div className="vg-identity"><span className="vg-logo" aria-hidden="true"><i/><i/><i/><i/></span>VoxGuard</div>
      <div className="vg-service"><span className={`vg-dot ${health ? "on" : ""}`}/>{health ? "API online" : offline ? "API offline" : "Connecting"}{health && <span className="vg-device">{health.device.toUpperCase()}</span>}
        {offline && <button type="button" onClick={() => setConnectionAttempt(x => x + 1)}>Retry</button>}
      </div>
    </div></header>
    <main className="vg-main">
      <div className="vg-intro"><h1>Acoustic Forensics Studio</h1><p>Analyze speech recordings for evidence of synthetic or altered audio.</p></div>
      <VerdictHud report={report} busy={busy} mode={health?.mode}/>
      <div className="vg-workbench">
        <section className="vg-panel" aria-labelledby="source-heading">
          <div className="vg-panel-head"><h2 id="source-heading"><Icon name="Upload"/>Audio input</h2></div>
          <div className="vg-input-body">
            <div className="vg-tabs" role="group" aria-label="Audio source">
              {(["Upload", "Microphone", "Presets"] as Tab[]).map(t => <button key={t} type="button" aria-pressed={tab === t} onClick={() => { if (t !== tab) { reset(); setTab(t); } }}><Icon name={t}/>{t}</button>)}
            </div>
            {tab === "Upload" && <div className={`vg-drop ${dragging ? "is-dragging" : ""}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false); }} onDrop={e => { e.preventDefault(); setDragging(false); const file = e.dataTransfer.files[0]; if (file) void run({ tab: "Upload", file }); }}>
              <div className="vg-drop-icon"><Icon name="Upload" size={23}/></div><strong>Drop an audio file here</strong>
              <span>WAV, FLAC, MP3, Ogg or WebM</span>
              <button type="button" className="vg-file-button" onClick={() => picker.current?.click()}>Choose file</button>
              <input ref={picker} type="file" hidden aria-label="Upload an audio file" accept=".wav,.flac,.mp3,.ogg,.webm" onChange={e => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void run({ tab: "Upload", file }); }}/>
            </div>}
            {tab === "Microphone" && <div className="vg-mic"><Microphone onRecorded={file => void run({ tab: "Microphone", file })}/></div>}
            {tab === "Presets" && <div className="vg-presets">
              {sampleError ? <div role="alert">{sampleError} <button type="button" onClick={() => setConnectionAttempt(x => x + 1)}>Retry presets</button></div> : !samples ? <p role="status">Loading presets…</p> : !samples.length ? <p>No presets are available.</p> : samples.map(s => <button key={s.id} type="button" aria-pressed={source?.tab === "Presets" && source.sample.id === s.id} onClick={() => void run({ tab: "Presets", sample: s })}><Icon name="file"/><span><strong>{s.title}</strong><small>{s.description}</small></span><Icon name="chevron" size={14}/></button>)}
            </div>}
            {error && <p className="vg-error" role="alert">{error}</p>}
            <div className="vg-actions"><span>{busy ? "Analysis in progress" : tab === "Upload" ? "20 MiB · Up to 120 s" : tab === "Microphone" ? "WAV recording" : `${samples?.length ?? 0} available`}</span>
              {busy ? <button type="button" className="vg-file-button" onClick={cancel}>Cancel</button> : <GlassButton material="tinted" size="sm" className="vg-analyze" disabled={!source} icon={<Icon name="play" size={14}/>} iconPosition="start" onClick={() => { if (source) void run(source); }}>Analyze audio</GlassButton>}
            </div>
          </div>
        </section>
        <SignalPreview source={source} report={report} busy={busy}/>
      </div>
      {report && <div className="vg-model-note"><Icon name="crosshair" size={16}/><span>Primary detector</span><strong>{report.result.model_results.find(m => m.model_id === report.result.verdict.primary_model_id)?.display_name ?? report.result.verdict.primary_model_id}</strong>{report.result.model_results[0]?.mode === "mock" && <em>Simulated results</em>}</div>}
    </main>
  </div>;
}
