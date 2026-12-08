import { useEffect, useMemo, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import type { AnalysisResult } from "../api";
import "./timeline-lens.css";

type Timeline = NonNullable<AnalysisResult["explainability"]["timeline"]>;
type Point = { time: number; probability: number };
const seconds = (time: number) => time.toFixed(2);
const percent = (probability: number) => Math.round(probability * 100);

function riskPoints(timeline: Timeline | null): Point[] {
  return timeline?.segments.map(segment => ({
    time: (segment.start_sec + segment.end_sec) / 2,
    probability: segment.spoof_probability,
  })) ?? [];
}

function riskPeaks(points: Point[], timeline: Timeline | null) {
  // Present one marker per flat-topped maximum, preserving its actual time.
  const peaks: Point[] = [];
  for (let i = 0; i < points.length; i++) {
    const first = i;
    while (i + 1 < points.length && points[i + 1].probability === points[first].probability) i++;
    const p = points[first].probability;
    const point = points[Math.floor((first + i) / 2)];
    if (p > (points[first - 1]?.probability ?? -1) && p > (points[i + 1]?.probability ?? -1)
        && timeline?.flagged_intervals.some(s => point.time >= s.start_sec && point.time <= s.end_sec)) {
      peaks.push(point);
    }
  }
  return peaks;
}

export function SpoofTimeline({ result }: { result: AnalysisResult }) {
  const container = useRef<HTMLDivElement>(null);
  const mediaHost = useRef<HTMLDivElement>(null);
  const player = useRef<WaveSurfer | null>(null);
  const [ready, setReady] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [error, setError] = useState("");
  const meta = result.audio_meta;
  const timeline = result.explainability.timeline;
  const corroborated = timeline?.model_id === "lfcc_rawnet2_consensus";
  const detectorName = result.model_results.find(row => row.model_id === timeline?.model_id)?.display_name;
  const duration = meta.duration_sec;
  const points = useMemo(() => riskPoints(timeline), [timeline]);
  const peaks = useMemo(() => riskPeaks(points, timeline), [points, timeline]);
  const path = useMemo(() => points.map(p => `${100 * p.time / duration},${100 * (1 - p.probability)}`).join(" "), [points, duration]);
  const mode = result.model_results[0]?.mode.toUpperCase();

  useEffect(() => {
    if (!container.current || !mediaHost.current) return;
    // WaveSurfer reads media.currentSrc in its constructor. A reused audio
    // element can still report the previous blob URL after src is cleared.
    const element = document.createElement("audio");
    element.preload = "metadata";
    element.setAttribute("aria-label", "Processed recording");
    mediaHost.current.appendChild(element);
    let active = true;
    setReady(false);
    setPlaying(false);
    setTime(0);
    setError("");
    const wave = WaveSurfer.create({
      container: container.current, media: element, height: 72, sampleRate: meta.sample_rate,
      waveColor: "#71bba9", progressColor: "#b3ffdf", cursorColor: "#f4fffb",
      cursorWidth: 1, normalize: false, interact: true, dragToSeek: true,
    });
    player.current = wave;
    function loadFailed() {
      if (!active) return;
      setReady(false);
      setPlaying(false);
      setError("The processed audio could not be loaded for playback.");
    }
    const subscriptions = [
      wave.on("ready", () => { if (active) setReady(true); }),
      wave.on("timeupdate", position => { if (active) setTime(position); }),
      wave.on("play", () => { if (active) setPlaying(true); }),
      wave.on("pause", () => { if (active) setPlaying(false); }),
      wave.on("finish", () => { if (active) setPlaying(false); }),
      wave.on("error", loadFailed),
    ];
    if (meta.processed_audio_base64) {
      void wave.load(meta.processed_audio_base64).catch(loadFailed);
    } else {
      loadFailed();
    }
    return () => {
      active = false;
      subscriptions.forEach(unsubscribe => unsubscribe());
      player.current = null;
      wave.pause();
      element.removeAttribute("src");
      element.load();
      wave.destroy();
      element.remove();
    };
  }, [meta.processed_audio_base64, meta.sample_rate]);

  function play(start?: number, end?: number) {
    const wave = player.current;
    if (!ready || !wave) return;
    setError("");
    void wave.play(start, end).catch(e => {
      if (wave === player.current && e?.name !== "AbortError") {
        setError("Playback could not start. Try the play control again.");
      }
    });
  }
  return (
    <section className="vg-panel tl-panel" aria-label="Spoof timeline">
      <header className="vg-panel-head">
        <h2>Spoof timeline</h2>
        <span className="vg-small-label">{mode}</span>
      </header>
      <div className="tl-body">
        <div className="tl-meta"><strong>{meta.filename}</strong><span>{meta.sample_rate / 1000} kHz · {seconds(duration)} s</span></div>
        <div className="tl-signal">
          <div className="tl-axis-label">Waveform</div>
          <div ref={container} className="tl-wave" aria-label="Processed waveform"/>
          <div ref={mediaHost}/>
          {timeline && points.length > 0 && <>
            <div className="tl-axis-label tl-risk-label"><span>{corroborated ? "Lower spoof probability · LFCC + LCNN and RawNet2" : `Spoof probability · ${detectorName ?? timeline.model_id}`}</span><span>0–100%</span></div>
            <div className="tl-risk-chart">
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img"
                aria-label="Window spoof probabilities over time with flagged regions shaded red">
                {timeline.flagged_intervals.map(s => <rect key={s.start_sec}
                  x={100 * s.start_sec / duration} y="0" width={100 * (s.end_sec - s.start_sec) / duration} height="100" fill="#753b3e" opacity=".56"/>)}
                <path d="M0 50H100" stroke="#6b8793" strokeDasharray="2 4" vectorEffect="non-scaling-stroke"/>
                <polyline points={path} fill="none" stroke="#ffb297" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
                {points.length === 1 && <line x1={100 * points[0].time / duration} x2={100 * points[0].time / duration} y1={100 * (1 - points[0].probability)} y2={100 * (1 - points[0].probability)} stroke="#ffb297" strokeWidth="5" strokeLinecap="round" vectorEffect="non-scaling-stroke"/>}
              </svg>
              <i className="tl-cursor" aria-hidden="true" style={{ left: `${Math.min(100, 100 * time / duration)}%` }}/>
              {peaks.map(p => <button type="button" key={p.time} className="tl-peak" disabled={!ready}
                style={{ left: `${100 * p.time / duration}%`, top: `${100 * (1 - p.probability)}%` }}
                title={`${seconds(p.time)} s · ${percent(p.probability)}% spoof`}
                aria-label={`Play risk peak at ${seconds(p.time)} seconds`}
                onClick={() => play(p.time)}/>)}
            </div>
          </>}
          <div className="tl-scale"><span>0 s</span><span>{seconds(duration / 2)} s</span><span>{seconds(duration)} s</span></div>
        </div>
        <div className="tl-transport">
          <button className="vg-file-button" type="button" disabled={!ready}
            onClick={() => playing ? player.current?.pause() : play(time >= duration ? 0 : undefined)}>
            {playing ? "Pause" : "Play audio"}
          </button>
          <input type="range" min="0" max={duration} step="any" value={Math.min(time, duration)}
            disabled={!ready} aria-label="Playback position" aria-valuetext={`${seconds(time)} seconds`}
            onChange={e => player.current?.setTime(Number(e.target.value))}/>
          <output>{seconds(time)} s</output>
        </div>
        {error && <p className="vg-error" role="alert">{error}</p>}
        {!ready && !error && <p className="tl-info" role="status">Loading waveform…</p>}
        {timeline ? <>
          <div className="tl-detail"><span>Flagged intervals</span><small>{timeline.window_sec} s window · {timeline.hop_sec} s hop</small></div>
          {timeline.flagged_intervals.length ? <div className="tl-intervals">
            {timeline.flagged_intervals.map(s => <button key={s.start_sec} type="button" disabled={!ready}
              aria-label={`Play flagged interval ${seconds(s.start_sec)} to ${seconds(s.end_sec)} seconds`}
              onClick={() => play(s.start_sec, s.end_sec)}>
              <span aria-hidden="true">▶</span> {seconds(s.start_sec)}–{seconds(s.end_sec)} s · {percent(s.peak_spoof_probability)}%
            </button>)}
          </div> : <p className="tl-info">No intervals were flagged.</p>}
        </> : <p className="tl-info">No risk timeline was returned for this analysis.</p>}
      </div>
    </section>
  );
}
