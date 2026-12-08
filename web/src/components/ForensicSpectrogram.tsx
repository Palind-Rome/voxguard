import { useEffect, useRef, useState } from "react";
import type { AnalysisResult } from "../api";
import "./timeline-lens.css";

export function ForensicSpectrogram({ result }: { result: AnalysisResult }) {
  const lens = result.explainability.gradcam;
  const dialog = useRef<HTMLDialogElement>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const mode = result.model_results[0]?.mode;
  useEffect(() => {
    dialog.current?.close();
  }, [result]);
  const images = lens ? [
    { title: "MFCC input", scale: "Mel frequency", url: lens.mfcc_spectrogram_base64 },
    { title: "LFCC input", scale: "Linear frequency", url: lens.lfcc_spectrogram_base64 },
    { title: "Grad-CAM", scale: "Spoof-class attribution", url: lens.lfcc_gradcam_base64 },
  ] : [];
  const current = selected !== null ? images[selected] : undefined;
  return (
    <section className="vg-panel fl-panel" aria-label="Forensic spectrogram">
      <header className="vg-panel-head">
        <h2>Forensic spectrogram</h2>
        <span className="vg-small-label">{mode === "mock" ? "Mock · Simulated" : mode?.toUpperCase()}</span>
      </header>
      {!lens ? <p className="fl-empty">No spectral explanation was returned for this analysis.</p> : <>
        <div className="fl-grid">
          {images.map((img, index) => <figure key={img.title}>
            <button type="button" aria-label={`Enlarge ${img.title} figure`} onClick={() => {
              setSelected(index);
              dialog.current?.showModal();
            }}>
              <img src={img.url} alt={`${img.title} by time and frequency`}/>
            </button>
            <figcaption><strong>{img.title}</strong><span>{img.scale}</span></figcaption>
          </figure>)}
        </div>
        <div className="fl-details">
          <div>
            <h3>Frequency-band energy</h3>
            <div className="fl-bar" aria-hidden="true">
              <i style={{ flexGrow: lens.low_freq_energy_ratio }}/>
              <i style={{ flexGrow: lens.high_freq_energy_ratio }}/>
            </div>
            <div className="fl-ratios">
              <span><i/>0–4 kHz <strong>{(100 * lens.low_freq_energy_ratio).toFixed(1)}%</strong></span>
              <span><i/>4–8 kHz <strong>{(100 * lens.high_freq_energy_ratio).toFixed(1)}%</strong></span>
            </div>
          </div>
          <div>
            <h3>Peak frequency band</h3>
            <strong className="fl-band">{lens.peak_freq_band_hz[1] > lens.peak_freq_band_hz[0]
              ? `${lens.peak_freq_band_hz.map(f => Number((f / 1000).toFixed(2))).join("–")} kHz`
              : "No positive peak"}</strong>
            <p>{lens.summary}</p>
          </div>
        </div>
      </>}
      <dialog ref={dialog} className="fl-dialog" aria-label="Expanded forensic figure"
        onClose={() => setSelected(null)}
        onClick={e => { if (e.target === dialog.current) dialog.current?.close(); }}>
        {current && <div>
          <div className="fl-dialog-heading"><strong>{current.title} · {current.scale}</strong>
            <button type="button" className="vg-file-button" onClick={() => dialog.current?.close()}>Close figure</button>
          </div>
          <img src={current.url} alt={`Expanded ${current.title} by time and frequency`}/>
        </div>}
      </dialog>
    </section>
  );
}
