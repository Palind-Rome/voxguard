import type { AnalysisResult } from '../api';
import './arena-lab.css';

export function ModelArena({ result }: { result: AnalysisResult }) {
  const rows = result.model_results;
  const disagreement = rows.some(row => row.label !== result.verdict.label);

  return (
    <section className="vg-panel vg-arena" aria-labelledby="arena-heading">
      <header className="vg-panel-head">
        <h2 id="arena-heading">Model arena</h2>
        <span className={disagreement ? 'al-disagreement' : 'al-muted'}>
          {disagreement ? 'Split verdict' : 'Consistent verdict'}
        </span>
      </header>
      <div className="al-grid">
        {rows.map(row => {
          const spoof = row.label === 'spoof';
          const confidence = 100 * (spoof ? row.spoof_probability : row.bonafide_probability);
          const different = row.label !== result.verdict.label;
          return (
            <article key={row.model_id} className={`al-model${different ? ' al-dissent' : ''}`}>
              <h3>{row.display_name}</h3>
              <div className="al-outcome">
                <strong className={spoof ? 'al-spoof' : 'al-bonafide'}>
                  {spoof ? 'Spoof' : 'Bona fide'}
                </strong>
                <span>{confidence.toFixed(1)}%</span>
              </div>
              <progress max="100" value={confidence} className={spoof ? 'al-spoof' : 'al-bonafide'}
                aria-label={`${row.display_name} verdict confidence`} />
              <div className="al-details">
                <span>{row.latency_ms.toFixed(1)} ms</span>
                {different && <span className="al-disagreement">Differs from primary</span>}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
