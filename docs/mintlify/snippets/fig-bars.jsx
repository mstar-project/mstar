// Grouped horizontal bars, with each value at its bar's end:
//
//   <BarsFigure caption="..." series={["M*", "vLLM-Omni, default config"]}
//     groups={[{ label: "Text to image", values: [6.9, 8.7] }]}
//     xMax={20} xTicks={[0, 5, 10, 15, 20]} xLabel="Median latency (s)" />
//
// The first series is M* and takes the accent colour, and the others are grays.
// Mintlify evaluates each snippet on its own, so the helpers sit inside the component.
// Styles are in style.css (.mfig).

export const BarsFigure = ({ caption, series = [], groups = [], xMax, xTicks = [], xLabel, decimals = 1 }) => {
  const W = 470, left = 100, right = 40, top = 4;
  const BAR = 13, INNER = 4, OUTER = 22;
  const groupH = series.length * BAR + (series.length - 1) * INNER;
  const ph = groups.length * groupH + (groups.length - 1) * OUTER;
  const H = top + ph + 52;
  const pw = W - left - right;
  const xv = (v) => left + (v / xMax) * pw;
  const colors = ["var(--fig-wire)", "var(--fig-s2)", "var(--fig-s3)"];
  const fmt = (v) => v.toFixed(decimals);

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <div style={{ display: "flex", flexWrap: "wrap", gap: 18, marginBottom: 14, fontSize: 13 }}>
          {series.map((s, k) => (
            <span key={s} style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <span style={{ width: 12, height: 12, borderRadius: 2, background: colors[k] }} />
              <span className={k === 0 ? "" : "mfig-muted"}>{s}</span>
            </span>
          ))}
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={xLabel} style={{ display: "block", fontSize: 12.5, maxWidth: W, margin: "0 auto" }}>
          {xTicks.map((t) => (
            <g key={t}>
              <line x1={xv(t)} x2={xv(t)} y1={top - 4} y2={top + ph + 4} stroke="var(--fig-grid)" strokeWidth="1" />
              <text x={xv(t)} y={top + ph + 22} textAnchor="middle" fill="var(--fig-muted)">{t}</text>
            </g>
          ))}
          <line x1={left} x2={left} y1={top - 4} y2={top + ph + 4} stroke="var(--fig-rule)" strokeWidth="1" />
          <text x={left + pw / 2} y={H - 6} textAnchor="middle" fill="var(--fig-muted)">{xLabel}</text>
          {groups.map((g, gi) => {
            const y0 = top + gi * (groupH + OUTER);
            return (
              <g key={g.label}>
                <text x={0} y={y0 + groupH / 2 + 4.5} fill="var(--fig-ink)" fontSize="13">{g.label}</text>
                {g.values.map((v, k) => {
                  const y = y0 + k * (BAR + INNER);
                  return (
                    <g key={k}>
                      <rect x={left} y={y} width={Math.max(1, xv(v) - left)} height={BAR} rx="2" fill={colors[k]} />
                      <text x={xv(v) + 7} y={y + BAR - 2.5} fill={k === 0 ? "var(--fig-ink)" : "var(--fig-muted)"}>{fmt(v)}</text>
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
