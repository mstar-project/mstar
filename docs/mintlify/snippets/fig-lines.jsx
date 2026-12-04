// Line charts of one measure against concurrency, with values on hover:
//
//   <LinesFigure caption="..." yLabel="Text tokens per second" panels={[{
//     title: "optional", x: [1, 2, 4, 8, 16], yMax: 600, yTicks: [0, 200, 400, 600],
//     series: [{ name: "M*", values: [...] }, { name: "vLLM-Omni", values: [...] }],
//   }]} />
//
// In each panel the first series is M* and takes the accent colour, and the others
// are grays. The third series is dashed, since its light gray is faint on white and it
// can sit on top of the second. The x axis is log2, so each doubling of concurrency
// gets the same width. Mintlify evaluates each snippet on its own, so the helpers sit
// inside the component. Styles are in style.css (.mfig).

export const LinesFigure = ({ caption, panels = [], yLabel, xLabel = "Concurrent requests" }) => {
  const [hover, setHover] = useState(null);
  const W = 470, H = 250;
  const left = 50, right = 46, top = 12, bottom = 44;
  const pw = W - left - right, ph = H - top - bottom;
  const colors = ["var(--fig-wire)", "var(--fig-s2)", "var(--fig-s3)"];
  const dashes = [undefined, undefined, "5 3"];
  const fmt = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1));

  const Panel = ({ panel, p }) => {
    const { x, series, yMax, yTicks } = panel;
    const lo = Math.log2(x[0]), span = Math.log2(x[x.length - 1]) - lo;
    const xi = (i) => left + ((Math.log2(x[i]) - lo) * pw) / span;
    const yv = (v) => top + ph - (v / yMax) * ph;
    const hi = hover && hover.p === p ? hover.i : null;
    const onMove = (e) => {
      const box = e.currentTarget.getBoundingClientRect();
      const px = ((e.clientX - box.left) / box.width) * W;
      let best = 0;
      x.forEach((_, i) => { if (Math.abs(xi(i) - px) < Math.abs(xi(best) - px)) best = i; });
      setHover({ p, i: best });
    };
    return (
      <div style={{ marginTop: p ? 26 : 0 }}>
        {panel.title && <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 6 }}>{panel.title}</div>}
        <div style={{ display: "flex", flexWrap: "wrap", gap: 18, marginBottom: 6, fontSize: 13 }}>
          {series.map((s, k) => (
            <span key={s.name} style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <svg width="18" height="8" aria-hidden="true" style={{ display: "block" }}>
                <line x1="0" y1="4" x2="18" y2="4" stroke={colors[k]} strokeWidth={k === 0 ? 2 : 1.5} strokeDasharray={dashes[k]} />
              </svg>
              <span className={k === 0 ? "" : "mfig-muted"}>{s.name}</span>
            </span>
          ))}
        </div>
        <div style={{ position: "relative" }}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            width="100%"
            role="img"
            aria-label={`${panel.title ? panel.title + ": " : ""}${yLabel} by ${xLabel.toLowerCase()}`}
            onMouseMove={onMove}
            onMouseLeave={() => setHover(null)}
            style={{ display: "block", overflow: "visible", fontSize: 12.5, maxWidth: W, margin: "0 auto" }}
          >
            {yTicks.map((t) => (
              <g key={t}>
                <line x1={left} x2={left + pw} y1={yv(t)} y2={yv(t)} stroke="var(--fig-grid)" strokeWidth="1" />
                <text x={left - 10} y={yv(t) + 4.5} textAnchor="end" fill="var(--fig-muted)">{t}</text>
              </g>
            ))}
            {x.map((v, i) => (
              <text key={v} x={xi(i)} y={top + ph + 21} textAnchor="middle" fill="var(--fig-muted)">{v}</text>
            ))}
            <text x={left + pw / 2} y={H - 6} textAnchor="middle" fill="var(--fig-muted)">{xLabel}</text>
            <text x={12} y={top + ph / 2} textAnchor="middle" fill="var(--fig-muted)" transform={`rotate(-90 12 ${top + ph / 2})`}>{yLabel}</text>
            {hi !== null && <line x1={xi(hi)} x2={xi(hi)} y1={top} y2={top + ph} stroke="var(--fig-rule)" strokeWidth="1" />}
            {[...series.map((s, k) => ({ s, k })).slice(1), { s: series[0], k: 0 }].map(({ s, k }) => {
              const d = s.values.map((v, i) => `${i ? "L" : "M"}${xi(i).toFixed(1)},${yv(v).toFixed(1)}`).join(" ");
              const last = s.values.length - 1;
              return (
                <g key={s.name}>
                  <path d={d} fill="none" stroke={colors[k]} strokeWidth={k === 0 ? 2 : 1.5} strokeDasharray={dashes[k]} strokeLinejoin="round" />
                  {s.values.map((v, i) => (
                    <circle key={i} cx={xi(i)} cy={yv(v)} r={hi === i ? 4 : 2.75} fill="var(--fig-bg)" stroke={colors[k]} strokeWidth="1.5" />
                  ))}
                  <text x={xi(last) + 10} y={yv(s.values[last]) + 4.5} fill={k === 0 ? "var(--fig-ink)" : "var(--fig-muted)"}>
                    {fmt(s.values[last])}
                  </text>
                </g>
              );
            })}
          </svg>
          {hi !== null && (
            <div
              style={{
                position: "absolute",
                top: 4,
                left: `${(xi(hi) / W) * 100}%`,
                transform: xi(hi) > W * 0.55 ? "translateX(calc(-100% - 12px))" : "translateX(12px)",
                padding: "6px 10px",
                border: "1px solid var(--fig-rule)",
                borderRadius: 6,
                background: "var(--fig-bg)",
                fontSize: 12.5,
                lineHeight: 1.55,
                pointerEvents: "none",
                whiteSpace: "nowrap",
              }}
            >
              <div className="mfig-muted">{x[hi]} concurrent {x[hi] === 1 ? "request" : "requests"}</div>
              {series.map((s, k) => (
                <div key={s.name} style={{ display: "flex", justifyContent: "space-between", gap: 16 }}>
                  <span className={k === 0 ? "" : "mfig-muted"}>{s.name}</span>
                  <span style={{ fontVariantNumeric: "tabular-nums" }}>{fmt(s.values[hi])}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        {panels.map((panel, p) => <Panel key={p} panel={panel} p={p} />)}
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
