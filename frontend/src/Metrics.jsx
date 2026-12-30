import { CLIPS, NEW_MODEL as N, OLD_MODEL } from "./metrics.js";

const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

function wilson(k, n) {
  const z = 1.96;
  const p = k / n;
  const scale = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / scale;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / scale;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

// Horizontal bar with a 95% CI whisker and an optional chance marker. All values 0..1.
function Bar({ label, sub, value, ci, chance, tone }) {
  return (
    <div className="mbar">
      <div className="mbar-label">
        <span>{label}</span>
        {sub && <small>{sub}</small>}
      </div>
      <div className="mbar-track" role="img"
        aria-label={`${label}: ${pct(value)}${ci ? `, 95% CI ${pct(ci[0])} to ${pct(ci[1])}` : ""}${chance != null ? `, chance ${pct(chance)}` : ""}`}>
        <div className={`mbar-fill ${tone}`} style={{ width: pct(value, 1) }} />
        {ci && <div className="mbar-ci" style={{ left: pct(ci[0], 1), width: pct(ci[1] - ci[0], 1) }} />}
        {chance != null && <div className="mbar-chance" style={{ left: pct(chance, 1) }} title={`chance ${pct(chance)}`} />}
      </div>
      <div className="mbar-value">{pct(value)}</div>
    </div>
  );
}

export default function Metrics() {
  const best = OLD_MODEL.find((m) => m.classes === 3);
  const exactCount = CLIPS.filter((c) => c.corrected === c.ref).length;
  const intentCount = CLIPS.filter((c) => c.corrected === c.ref || c.intentPreserved).length;
  const intentRate = intentCount / CLIPS.length;
  const intentCi = wilson(intentCount, CLIPS.length);

  return (
    <div className="metrics">
      <section className="mcard">
        <h2 className="mcard-title">Current model at a glance</h2>
        <div className="kpis">
          <div className="kpi">
            <div className="kpi-value">{pct(intentRate, 1)}</div>
            <div className="kpi-label">core intent retained<br /><small>{intentCount}/{CLIPS.length} reviewed · {exactCount} exact</small></div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{pct(N.werCorrected, 1)}</div>
            <div className="kpi-label">word error rate<br /><small>{pct(N.werRaw, 1)} before correction</small></div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{pct(N.inTop5.k / N.inTop5.n)}</div>
            <div className="kpi-label">right answer in top 5<br /><small>"Did you mean" chips</small></div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{N.medianTotalSeconds.toFixed(1)} s</div>
            <div className="kpi-label">per sentence (median)<br /><small>{N.medianModelSeconds.toFixed(1)} s of that is the model</small></div>
          </div>
        </div>
        <p className="mnote">
          Saved Auto-AVSR evaluation: {N.clips} clips from {N.speakers} speaker ({N.words} words), measured {N.measuredOn}.
          The speaker was unseen during training. The meaning score below is a separate review of these saved transcripts.
        </p>
      </section>

      <section className="mcard comparison-card">
        <div className="comparison-heading">
          <div>
            <h2 className="mcard-title">Old prototype vs current app</h2>
            <p className="mnote">Two approaches to lip reading, measured on different tasks and test sets.</p>
          </div>
          <span className="comparison-badge">Results at a glance</span>
        </div>

        <div className="comparison-charts">
          <div className="chart-panel">
            <div className="chart-heading">
              <span className="chart-icon old-icon">01</span>
              <div><h3>Old prototype</h3><p>Choose the phrase from a fixed list</p></div>
            </div>
            <div className="chart-stat"><strong>{pct(best.acc, 1)}</strong><span>best result · 3 phrases</span></div>
            <div className="mbars comparison-bars">
              {OLD_MODEL.map((m) => (
                <Bar key={m.model} label={`${m.classes} ${m.classes === 1 ? "phrase" : "phrases"}`} sub={`chance ${pct(m.chance)} · ${m.n} clips`} value={m.acc} ci={m.ci} chance={m.chance} tone="old" />
              ))}
            </div>
            <div className="chart-legend"><span className="legend-fill old-legend" />accuracy <span className="legend-ci" />95% interval <span className="legend-chance" />chance</div>
          </div>

          <div className="chart-panel current-panel">
            <div className="chart-heading">
              <span className="chart-icon new-icon">02</span>
              <div><h3>Current app</h3><p>Read any sentence, not a preset phrase</p></div>
            </div>
            <div className="chart-stat"><strong>{pct(intentRate, 1)}</strong><span>core intent retained · human reviewed</span></div>
            <div className="mbars comparison-bars">
              <Bar label="Intent retained" sub={`${intentCount}/${CLIPS.length} · reviewed`} value={intentRate} ci={intentCi} tone="new" />
              <Bar label="Exact, raw model" sub={`${N.exactRaw.k}/${N.exactRaw.n} sentences`} value={N.exactRaw.k / N.exactRaw.n} ci={N.exactRaw.ci} tone="new" />
              <Bar label="Exact wording" sub={`${exactCount}/${CLIPS.length} sentences`} value={exactCount / CLIPS.length} ci={N.exactCorrected.ci} tone="new-soft" />
              <Bar label="Correct in top 5" sub={`${N.inTop5.k}/${N.inTop5.n} sentences`} value={N.inTop5.k / N.inTop5.n} ci={N.inTop5.ci} tone="new-soft" />
            </div>
            <div className="chart-legend"><span className="legend-fill new-legend" />share of test sentences <span className="legend-ci" />95% interval</div>
          </div>
        </div>

        <div className="comparison-bottom">
          <div className="wer-panel">
            <div><span className="eyebrow">WORD ERROR RATE <span>lower is better</span></span><p>How many words differ from what was said?</p></div>
            <div className="wer-values">
              <div><strong>{pct(N.werRaw, 1)}</strong><span>raw model</span></div>
              <span className="wer-arrow" aria-hidden="true">→</span>
              <div className="wer-improved"><strong>{pct(N.werCorrected, 1)}</strong><span>after correction</span></div>
            </div>
          </div>
          <div className="scope-panel">
            <div className="scope-item"><span className="scope-dot old-dot" /><div><strong>Old prototype</strong><span>ResNet-18 + BiLSTM · 2–10 preset phrases</span><small>MIRACL-VC1 · 3 unseen speakers · 60–300 clips</small></div></div>
            <div className="scope-item"><span className="scope-dot new-dot" /><div><strong>Current app</strong><span>Auto-AVSR · open-vocabulary sentences</span><small>Webcam recordings · 1 unseen speaker · 30 clips</small></div></div>
          </div>
        </div>
        <p className="comparison-caveat">These results are indicative, not a head-to-head benchmark: the models used different datasets and solved different tasks. The current test is small, so its confidence intervals are wide.</p>
      </section>

      <section className="mcard">
        <h2 className="mcard-title">Every test sentence (current app)</h2>
        <div className="mtable-wrap">
          <table className="mtable clips">
            <thead>
              <tr><th scope="col">#</th><th scope="col">Said</th><th scope="col">Model read</th><th scope="col">After LLM</th><th scope="col">Meaning review</th><th scope="col">Top 5</th></tr>
            </thead>
            <tbody>
              {CLIPS.map((c, i) => (
                <tr key={i}>
                  <td>{i}</td>
                  <td>{c.ref}</td>
                  <td className={c.raw === c.ref ? "ok" : "bad"}>{c.raw}</td>
                  <td className={c.corrected === c.ref ? "ok" : "bad"}>{c.corrected}</td>
                  <td><span title={c.intentReason || (c.corrected === c.ref ? "Same normalized wording." : "Main request or statement changed.")} className={`meaning-tag ${c.corrected === c.ref ? "exact" : c.intentPreserved ? "intent" : "changed"}`}>{c.corrected === c.ref ? "exact" : c.intentPreserved ? "intent kept" : "changed"}</span></td>
                  <td>{c.inTop5 ? "yes" : "no"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mnote">Meaning review accepts a non-exact sentence when its central request or statement is retained. This is a human review of the saved 30 outputs; exact wording is shown separately.</p>
      </section>

      <section className="mcard">
        <h2 className="mcard-title">Read these numbers with care</h2>
        <ul className="mcaveats">
          <li>The two models were tested on different data and different tasks, so the comparison is indicative, not head-to-head.</li>
          <li>The current numbers come from one speaker and 30 saved sentences. The meaning-preserved score is a human review, not a fresh model run; the confidence intervals are wide.</li>
          <li>The LLM step was run without chat history. In the app it gets the last 5 sentences, which can help or hurt.</li>
          <li>Old numbers are from <code>legacy/ANALYSIS.md</code>; the best old result was picked after trying several phrase subsets, so it is optimistic.</li>
        </ul>
      </section>
    </div>
  );
}
