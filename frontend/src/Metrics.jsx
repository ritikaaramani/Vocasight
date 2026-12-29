import { CLIPS, NEW_MODEL as N, OLD_MODEL } from "./metrics.js";

const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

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
  const all10 = OLD_MODEL.find((m) => m.classes === 10);

  return (
    <div className="metrics">
      <section className="mcard">
        <h2 className="mcard-title">Current model at a glance</h2>
        <div className="kpis">
          <div className="kpi">
            <div className="kpi-value">{pct(N.exactCorrected.k / N.exactCorrected.n)}</div>
            <div className="kpi-label">sentences fully right<br /><small>{N.exactCorrected.k}/{N.exactCorrected.n}, after LLM correction</small></div>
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
          Auto-AVSR through the real backend, {N.clips} clips from {N.speakers} speaker ({N.words} words), measured {N.measuredOn}.
          The model never saw this speaker during training.
        </p>
      </section>

      <section className="mcard">
        <h2 className="mcard-title">Old prototype vs current app</h2>
        <div className="mtable-wrap">
          <table className="mtable">
            <thead>
              <tr><th scope="col"></th><th scope="col">Old prototype (v1)</th><th scope="col">Current app</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">Model</th><td>ImageNet ResNet-18 + BiLSTM, trained by us</td><td>Auto-AVSR, pretrained on LRS3 (TED talks)</td></tr>
              <tr><th scope="row">What it outputs</th><td>One of a fixed list of 2–10 phrases</td><td>Any English sentence (open vocabulary)</td></tr>
              <tr><th scope="row">Best accuracy, new speakers</th><td>{pct(best.acc, 1)} picking from <strong>3</strong> phrases</td><td>{pct(N.exactCorrected.k / N.exactCorrected.n)} of whole sentences exactly right, from <strong>any</strong> sentence</td></tr>
              <tr><th scope="row">With all 10 phrases</th><td>{pct(all10.acc)} (chance is 10%)</td><td>not limited to a list</td></tr>
              <tr><th scope="row">Seen vs new speakers</th><td>{pct(best.seen, 1)} vs {pct(best.acc, 1)}: memorised faces</td><td>Tested only on a speaker it never saw</td></tr>
              <tr><th scope="row">Word error rate</th><td>not applicable (classifier)</td><td>{pct(N.werCorrected, 1)} ({pct(N.werRaw, 1)} raw)</td></tr>
              <tr><th scope="row">Alternatives shown</th><td>None</td><td>Top 5 guesses; right one is there {pct(N.inTop5.k / N.inTop5.n)} of the time</td></tr>
              <tr><th scope="row">Test set</th><td>MIRACL-VC1, 3 unseen speakers, 60–300 clips</td><td>Our webcam, 1 speaker, 30 clips</td></tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="mcard">
        <h2 className="mcard-title">Accuracy on new speakers</h2>
        <p className="mnote">
          Bars show accuracy; the darker band is the 95% confidence interval; the line marks the chance level for the old
          classifiers. The old model only had to pick from a short list; the current one has to get the whole sentence
          right with no list, which is a much harder task.
        </p>
        <div className="mbars">
          <div className="mgroup-title">Old prototype: phrase picked from a list</div>
          {OLD_MODEL.map((m) => (
            <Bar key={m.model} label={`${m.classes} phrases`} sub={m.model} value={m.acc} ci={m.ci} chance={m.chance} tone="old" />
          ))}
          <div className="mgroup-title">Current app: whole sentence, any wording</div>
          <Bar label="Exact, raw model" sub={`${N.exactRaw.k}/${N.exactRaw.n}`} value={N.exactRaw.k / N.exactRaw.n} ci={N.exactRaw.ci} tone="new" />
          <Bar label="Exact, after LLM" sub={`${N.exactCorrected.k}/${N.exactCorrected.n}`} value={N.exactCorrected.k / N.exactCorrected.n} ci={N.exactCorrected.ci} tone="new" />
          <Bar label="In top 5 guesses" sub={`${N.inTop5.k}/${N.inTop5.n}`} value={N.inTop5.k / N.inTop5.n} ci={N.inTop5.ci} tone="new" />
        </div>
      </section>

      <section className="mcard">
        <h2 className="mcard-title">Every test sentence (current app)</h2>
        <div className="mtable-wrap">
          <table className="mtable clips">
            <thead>
              <tr><th scope="col">#</th><th scope="col">Said</th><th scope="col">Model read</th><th scope="col">After LLM</th><th scope="col">Top 5</th></tr>
            </thead>
            <tbody>
              {CLIPS.map((c, i) => (
                <tr key={i}>
                  <td>{i}</td>
                  <td>{c.ref}</td>
                  <td className={c.raw === c.ref ? "ok" : "bad"}>{c.raw}</td>
                  <td className={c.corrected === c.ref ? "ok" : "bad"}>{c.corrected}</td>
                  <td>{c.inTop5 ? "yes" : "no"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mnote">Green: exactly right. Compared in lowercase without punctuation.</p>
      </section>

      <section className="mcard">
        <h2 className="mcard-title">Read these numbers with care</h2>
        <ul className="mcaveats">
          <li>The two models were tested on different data and different tasks, so the comparison is indicative, not head-to-head.</li>
          <li>The current numbers come from one speaker and 30 sentences. The confidence intervals are wide (about ±17 points).</li>
          <li>The LLM step was run without chat history. In the app it gets the last 5 sentences, which can help or hurt.</li>
          <li>Old numbers are from <code>legacy/ANALYSIS.md</code>; the best old result was picked after trying several phrase subsets, so it is optimistic.</li>
        </ul>
      </section>
    </div>
  );
}
