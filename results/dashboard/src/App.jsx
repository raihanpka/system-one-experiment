import { useEffect, useState } from "react";
import data from "./data.json";

/* One floating tooltip for the page. Shows on hover or keyboard focus, closes on Escape or blur. */
function useTip() {
  const [tip, setTip] = useState(null);
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && setTip(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return {
    tip,
    show: (e, lines) => {
      const r = e.currentTarget.getBoundingClientRect();
      setTip({ x: r.left + r.width / 2, y: r.top, lines });
    },
    hide: () => setTip(null),
  };
}

function Tip({ tip }) {
  if (!tip) return null;
  const W = 260;
  const left = Math.min(Math.max(8, tip.x - W / 2), window.innerWidth - W - 8);
  return (
    <div className="tip" role="tooltip" style={{ left, top: Math.max(8, tip.y - 10), width: W }}>
      {tip.lines.map(([k, v]) => (
        <div key={k} className="tipRow">
          <span>{k}</span>
          <b>{v}</b>
        </div>
      ))}
    </div>
  );
}

const samples = data.samples;
const fields = [...new Set(data.rows.map((r) => r.field))];
const total = data.rows.length;
const at = (sid, f) => data.rows.find((r) => r.sample === sid && r.field === f);
const rightIn = (sid) => data.rows.filter((r) => r.sample === sid && r.right).length;
const failures = data.failures;
const empties = failures.filter((f) => f.type === "empty");
const filled = failures.filter((f) => f.type === "filled");
const correct = total - failures.length;
const col = data.column_top1;
const ms = data.model_stats;
const de = data.deepeval[0];
const M = data.matrix["hardest_noisy-000"];
const fmtVal = (v) => (typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 2 }) : v);
const colIndex = Object.fromEntries(
  Object.entries(data.columns).map(([sid, cols]) => [sid, Object.fromEntries(cols.map((c) => [c.name, c]))]),
);
// Only codes that are hard to read (ALL-CAPS or _CAPS) get a tooltip, with their plain meaning.
const isCryptic = (name) => /[A-Z]{3,}/.test(name) || /_[A-Z]/.test(name);

// Input column name. Cryptic codes show their plain meaning on hover; readable names stay plain.
function ColName({ sid, name, tipProps }) {
  if (!isCryptic(name)) return <code className="colName">{name}</code>;
  const c = colIndex[sid]?.[name];
  const meaning = c && c.means ? c.means : "no template field";
  return (
    <code className="colName cryptic" {...tipProps([[name, meaning]])}>
      {name}
    </code>
  );
}

// Rule text where every input column name gets the tooltip.
function RuleText({ sid, text, tipProps }) {
  const parts = text.split(/([A-Za-z_][\w-]*)/);
  return parts.map((part, i) =>
    colIndex[sid]?.[part] ? <ColName key={i} sid={sid} name={part} tipProps={tipProps} /> : <span key={i}>{part}</span>,
  );
}

const Hl = ({ children }) => <span className="hl">{children}</span>;
const Frac = ({ a, b }) => <Hl>{a} / {b}</Hl>;

function bestIdx(fi) {
  let b = 0;
  for (let c = 1; c < M.columns.length; c++) if (M.scores[c][fi] > M.scores[b][fi]) b = c;
  return b;
}

export default function App() {
  const { tip, show, hide } = useTip();
  const hoverProps = (lines) => ({
    onMouseEnter: (e) => show(e, lines),
    onMouseLeave: hide,
  });
  const tipProps = (lines) => ({
    tabIndex: 0,
    onMouseEnter: (e) => show(e, lines),
    onMouseLeave: hide,
    onFocus: (e) => show(e, lines),
    onBlur: hide,
  });

  return (
    <div className="page">
      <header className="band">
        <div className="bandInner">
          <div className="brand">Column Mapping</div>
          <h1>
            <Frac a={correct} b={total} /> fields fully correct. Source column right <Frac a={col.right} b={col.total} />.
          </h1>
          <p className="bandSub">{data.model}</p>
        </div>
      </header>

      <main>
        <section className="split">
          <div>
            <h2>Decision</h2>
            <p className="verdict">Use it for column mapping. Not yet for an unattended 1:1 file.</p>
          </div>
          <table className="plain">
            <tbody>
              <tr><th>Use now</th><td>Source column right: <Frac a={col.right} b={col.total} /> fields that have a source.</td></tr>
              <tr><th>Not yet</th><td>Full 1:1 file: <Frac a={correct} b={total} /> fields right. 100% not reached.</td></tr>
              <tr><th>Biggest gap</th><td>Left empty although the source exists: <Frac a={empties.length} b={total} />. Filled with no source: <Frac a={filled.length} b={total} />.</td></tr>
              <tr><th>DeepEval</th><td>Fields right <Hl>{de.fields_right.toFixed(3)}</Hl> · source accuracy {de.source_accuracy.toFixed(3)} (mean of 4 samples)</td></tr>
            </tbody>
          </table>
        </section>

        <section>
          <h2>Outcome of all {total} fields</h2>
          <div className="stack" role="img" aria-label={`${correct} correct, ${empties.length} left empty, ${filled.length} filled wrongly`}>
            <div className="seg ok" style={{ width: `${(correct / total) * 100}%` }}>{correct} correct</div>
            <div className="seg amber" style={{ width: `${(empties.length / total) * 100}%` }}>{empties.length}</div>
            <div className="seg red" style={{ width: `${(filled.length / total) * 100}%` }}>{filled.length}</div>
          </div>
          <div className="legend">
            <span><i className="sw ok" /> Correct</span>
            <span><i className="sw amber" /> Left empty, source exists</span>
            <span><i className="sw red" /> Filled, no source</span>
          </div>
        </section>

        <section>
          <h2>By sample</h2>
          <table className="samples">
            <thead>
              <tr>
                <th>Sample</th>
                <th>Each dot is one field. Blue = right, red = wrong.</th>
                <th className="num">Right</th>
              </tr>
            </thead>
            <tbody>
              {samples.map((s) => (
                <tr key={s.id}>
                  <td className="name">{s.label} · {s.name}</td>
                  <td>
                    <div className="dots">
                      {fields.map((f) => {
                        const r = at(s.id, f);
                        return (
                          <i
                            key={f}
                            aria-label={`${f}: ${r.right ? "correct" : "wrong"}`}
                            className={r.right ? "dOk" : "dBad"}
                            {...tipProps([
                              ["Field", f],
                              ["Result", r.right ? "Correct" : r.available ? "Left empty, source exists" : "Filled, no source"],
                              ["Score", r.score.toFixed(2)],
                              ["Model chose", (r.set || []).join(" + ") || "none"],
                            ])}
                          />
                        );
                      })}
                    </div>
                  </td>
                  <td className="num"><Frac a={rightIn(s.id)} b={fields.length} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section>
          <h2>Where it fails</h2>
          <blockquote className="note">Input values come from each sample's first row; Check applies the correct rule to them.</blockquote>
          <div className="tableWrap">
            <table className="fails">
              <thead>
                <tr>
                  <th>Sample</th>
                  <th>Field</th>
                  <th>Input data</th>
                  <th>Correct rule</th>
                  <th className="num">Expected</th>
                  <th className="num">Model output</th>
                  <th>Check</th>
                  <th className="num">Score / threshold</th>
                </tr>
              </thead>
              <tbody>
                {[...empties, ...filled].map((f) => (
                  <tr key={f.sample + f.field}>
                    <td>{f.sample}</td>
                    <td><code>{f.field}</code></td>
                    <td>
                      {Object.keys(f.inputs).length
                        ? Object.entries(f.inputs).map(([k, v]) => (
                            <div key={k} className="kv"><ColName sid={f.sample_name} name={k} tipProps={tipProps} /> = {fmtVal(v)}</div>
                          ))
                        : <span className="muted">No input column for it</span>}
                    </td>
                    <td><RuleText sid={f.sample_name} text={f.rule} tipProps={tipProps} /></td>
                    <td className="num"><Hl>{fmtVal(f.expected)}</Hl></td>
                    <td className="num">{fmtVal(f.model)}</td>
                    <td>{f.calc ? <span className="calc">{f.calc.shown}</span> : <span className="muted">{f.type === "filled" ? "Correct output is empty" : "—"}</span>}</td>
                    <td className="num">{f.score.toFixed(2)}<br /><span className="muted small">threshold {f.kind === "copy" || f.kind === "year" || f.kind === "lookup" ? "0.40" : "0.70"}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <blockquote className="note">
            Left empty: column set right in {empties.filter((f) => f.set_ok).length} of {empties.length}, and the formula was correct, but the score stayed under the threshold.
          </blockquote>
        </section>

        <section>
          <h2>How the Decisions model is used</h2>
          <ol className="steps">
            <li><b>Field kind</b>Read from the field description: copy, join, arithmetic, date, year, or lookup.</li>
            <li><b>Column scores</b>Each input column gets a raw score against every output field.</li>
            <li><b>Column set and formula</b>The model picks a set from the top 5 columns, or none, then a formula.</li>
            <li><b>Fill decision</b>Derived fields fill at 0.70 or more, copied at 0.40 or more, otherwise empty.</li>
          </ol>
          <blockquote className="note">Recorded run: {ms.questions} model questions over 4 files, {ms.tokens.toLocaleString("en-US")} tokens, {ms.seconds} s total; score matrix below for sample D (darker = higher raw score, outlined = top column).</blockquote>
          <div className="heatWrap">
            <table className="heat">
              <thead>
                <tr>
                  <th className="stick" scope="col">Output field</th>
                  {M.columns.map((c) => <th key={c} scope="col" className="colHead"><ColName sid="hardest_noisy-000" name={c} tipProps={tipProps} /></th>)}
                </tr>
              </thead>
              <tbody>
                {fields.map((f, fi) => {
                  const lo = Math.min(...M.columns.map((_, c) => M.scores[c][fi]));
                  const hi = Math.max(...M.columns.map((_, c) => M.scores[c][fi]));
                  const best = bestIdx(fi);
                  return (
                    <tr key={f}>
                      <th scope="row" className="stick">{f}</th>
                      {M.columns.map((c, ci) => {
                        const v = M.scores[ci][fi];
                        const t = (v - lo) / (hi - lo || 1);
                        const rank = 1 + M.columns.filter((_, k) => M.scores[k][fi] > v).length;
                        return (
                          <td
                            key={c}
                            className={ci === best ? "best" : ""}
                            style={{ background: `rgba(31,78,196,${(0.05 + 0.85 * t).toFixed(2)})` }}
                            {...hoverProps([
                              ["Input column", c],
                              ["Output field", f],
                              ["Raw score", v.toFixed(2)],
                              ["Rank for this field", `${rank} of ${M.columns.length}`],
                              ["Top column", ci === best ? "Yes" : "No"],
                            ])}
                          />
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        <section>
          <h2>Next fixes</h2>
          <table>
            <thead><tr><th>Gap</th><th className="num">Fields</th><th>Fix</th></tr></thead>
            <tbody>
              <tr>
                <td>Right column, score under threshold</td>
                <td className="num"><Frac a={empties.length} b={total} /></td>
                <td>The formula is right in most cases. Needs a second signal to pass 0.70, which score 0.88 to 0.89.</td>
              </tr>
              <tr>
                <td>Filled with no source</td>
                <td className="num"><Frac a={filled.length} b={total} /></td>
                <td>The model finds plausible operands for <code>claim_age_days</code> and <code>total_charge</code>. Needs an explicit no-source test.</td>
              </tr>
              <tr>
                <td>Same field fails in several samples</td>
                <td className="num">3 of 4 samples</td>
                <td><code>total_charge</code> fails in 3 samples. Bind their named operands to the chosen columns.</td>
              </tr>
            </tbody>
          </table>
        </section>
      </main>

      <footer>All counts are x / y against ground truth.</footer>
      <Tip tip={tip} />
    </div>
  );
}
