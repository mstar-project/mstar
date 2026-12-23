// One model's graph: its nodes, the walks each runs, the edges between them and the
// state each keeps between steps. For Worked examples and the model recipe pages:
//
//   <ModelGraphFigure
//     caption="..."
//     nodes={[
//       { name: "LLM", role: "llm", keeps: ["KV pages", "sampler"],
//         walks: [{ name: "prefill" }, { name: "decode", loop: "once per token" }] },
//       { name: "snac_decoder", role: "dec",
//         walks: [{ name: "snac_chunk", note: "once per window", out: "audio" }] },
//     ]}
//     edges={[{ from: "LLM", to: "snac_decoder", kind: "stream" }]}
//   />
//
// Nodes are rows, in the order given, so list them in data-flow order. role is enc, llm,
// dec or ctl and sets the colours. A walk is { name, loop, note, out }: loop is true or a
// phrase after "loops" (a dashed outline either way), note is a muted phrase after the
// pill, and out is what the walk emits to the client. { text } is a muted item among
// the pills, for walks left out. keeps lists what the node keeps between steps; an empty
// or missing list reads "none". An edge is { from, to, kind, label }: kind is "edge"
// (solid), "stream" (a StreamingGraphEdge, dashed) or "signal" (an output the conductor
// keeps for a later walk, dotted). An edge to the next row is a straight arrow with its
// label beside it ("streams" or "signal" by default). Any other edge, skipping rows or
// going up, runs in a lane on the left, and a legend names a dashed or dotted kind there.
// Leave out loop-back edges: the dashed walk already shows the loop, and an edge going up
// meets the pill at the same point as a lane edge leaving it. Each row is laid out by the
// browser, so its connectors are drawn per row from the pill's fixed offset and need no
// measuring. Mintlify evaluates each snippet on its own, so the helpers sit inside the
// component. Styles are in style.css (.mfig).

export const ModelGraphFigure = ({ caption, nodes = [], edges = [] }) => {
  const PH = 28, PB = 20, PT = 6, HEAD_PT = 14, GAP = 5, HEAD = 6.5, B = 1.25;
  const AX = 16, LANE0 = 2, LANE_GAP = 10, STUB = 16, R = 6, PAD = 16;
  const mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  const roleColor = (r) => `var(--fig-${r || "ctl"})`;
  const roleTint = (r) => `var(--fig-${r || "ctl"}-tint)`;
  const styles = {
    edge: { dash: undefined, word: null },
    stream: { dash: "5 3", word: "streams" },
    signal: { dash: "1.5 2.5", word: "signal" },
  };

  const index = Object.fromEntries(nodes.map((n, i) => [n.name, i]));
  const pillW = Math.max(64, ...nodes.map((n) => Math.ceil(n.name.length * 7.6) + 20));
  const all = edges.map((e) => ({ ...e, a: index[e.from], b: index[e.to], kind: e.kind || "edge" }));
  const straight = all.filter((e) => e.b === e.a + 1);
  const routed = all.filter((e) => e.b !== e.a + 1);

  // Edges into one node from the same side share a lane, so they read as one rail into
  // it. Longer spans take the outer lanes, so lanes nest instead of crossing.
  const groups = [];
  routed
    .slice()
    .sort((x, y) => Math.abs(y.b - y.a) - Math.abs(x.b - x.a))
    .forEach((e) => {
      const key = `${e.b}:${e.b > e.a ? "down" : "up"}:${e.kind}`;
      let g = groups.find((x) => x.key === key);
      if (!g) groups.push((g = { key, edges: [] }));
      g.edges.push(e);
    });
  groups.forEach((g, k) => g.edges.forEach((e) => { e.lane = k; }));
  const G = groups.length ? LANE0 + (groups.length - 1) * LANE_GAP + STUB + GAP : 0;
  const laneX = (k) => LANE0 + k * LANE_GAP;
  const nodeCol = G + pillW;

  const rowTop = (i) => (i === 0 ? HEAD_PT : PT);
  const last = nodes.length - 1;
  const rowBottom = (i) => (i === last ? 2 : PB);

  // One SVG per node cell, as tall as the cell. Lines run to y="100%", the bottom of a
  // row the browser sized, and everything else sits at the pill's fixed offset.
  const connectors = (i) => {
    const pt = rowTop(i);
    const mid = pt + PH / 2;
    const parts = [];
    const stroke = (kind) => ({ stroke: "var(--fig-wire)", strokeWidth: B, strokeDasharray: styles[kind].dash, fill: "none" });
    const labels = [];
    const x = G + AX;
    straight.forEach((e, k) => {
      if (e.a === i) {
        parts.push(<line key={"so" + k} x1={x} y1={pt + PH + GAP} x2={x} y2="100%" {...stroke(e.kind)} />);
        const word = e.label ?? styles[e.kind].word;
        if (word) {
          labels.push(
            <span key={"sl" + k} className="mfig-wire" style={{ position: "absolute", left: x + 7, top: pt + PH + GAP, fontSize: 11.5, lineHeight: "14px", whiteSpace: "nowrap" }}>
              {word}
            </span>
          );
        }
      }
      if (e.b === i) {
        const tip = pt - GAP;
        parts.push(<line key={"si" + k} x1={x} y1="0" x2={x} y2={tip - HEAD} {...stroke(e.kind)} />);
        parts.push(<path key={"sh" + k} d={`M${x} ${tip} L${x - 3.25} ${tip - HEAD} L${x + 3.25} ${tip - HEAD} Z`} fill="var(--fig-wire)" />);
      }
    });
    routed.forEach((e, k) => {
      const lo = Math.min(e.a, e.b), hi = Math.max(e.a, e.b);
      if (i < lo || i > hi) return;
      const lx = laneX(e.lane);
      const tip = G - GAP;
      const end = i === e.b ? tip - HEAD : tip;
      if (i === lo) {
        parts.push(<path key={"rt" + k} d={`M${end} ${mid} L${lx + R} ${mid} Q${lx} ${mid} ${lx} ${mid + R}`} {...stroke(e.kind)} />);
        parts.push(<line key={"rv" + k} x1={lx} y1={mid + R} x2={lx} y2="100%" {...stroke(e.kind)} />);
      } else if (i === hi) {
        parts.push(<line key={"rv" + k} x1={lx} y1="0" x2={lx} y2={mid - R} {...stroke(e.kind)} />);
        parts.push(<path key={"rb" + k} d={`M${lx} ${mid - R} Q${lx} ${mid} ${lx + R} ${mid} L${end} ${mid}`} {...stroke(e.kind)} />);
      } else {
        parts.push(<line key={"rm" + k} x1={lx} y1="0" x2={lx} y2="100%" {...stroke(e.kind)} />);
      }
      if (i === e.b) {
        parts.push(<path key={"rh" + k} d={`M${tip} ${mid} L${tip - HEAD} ${mid - 3.25} L${tip - HEAD} ${mid + 3.25} Z`} fill="var(--fig-wire)" />);
      }
    });
    return [
      <svg key="c" width={nodeCol} height="100%" aria-hidden="true"
        style={{ position: "absolute", left: 0, top: 0, overflow: "visible", display: "block" }}>
        {parts}
      </svg>,
      ...labels,
    ];
  };

  const Arrow = () => (
    <svg width="18" height="10" viewBox="0 0 18 10" aria-hidden="true" style={{ display: "block", flex: "none" }}>
      <line x1="0" y1="5" x2="12" y2="5" stroke="var(--fig-wire)" strokeWidth="1.25" />
      <path d="M18 5 L11.5 1.75 L11.5 8.25 Z" fill="var(--fig-wire)" />
    </svg>
  );

  const walk = (w, role, key) => {
    if (w.text) {
      return (
        <span key={key} className="mfig-muted" style={{ height: PH, display: "flex", alignItems: "center", fontSize: 12.5, whiteSpace: "nowrap" }}>
          {w.text}
        </span>
      );
    }
    const after = w.loop ? (w.loop === true ? null : `loops ${w.loop}`) : w.note;
    // The label and output follow the pill, or move under it as one piece when the
    // column is too narrow for the three on a line.
    return (
      <div key={key} style={{ display: "flex", flexWrap: "wrap", alignItems: "center", columnGap: 6, rowGap: 2, maxWidth: "100%" }}>
        <span
          style={{
            display: "flex", alignItems: "center", height: PH, boxSizing: "border-box", padding: "0 6px",
            borderRadius: 6, border: w.loop ? "1px dashed var(--fig-wire)" : `1px solid ${roleColor(role)}`,
            background: roleTint(role), fontFamily: mono, fontSize: 12, whiteSpace: "nowrap",
          }}
        >
          {w.name}
        </span>
        {(after || w.out) && (
          <span style={{ display: "flex", alignItems: "center", gap: 6, whiteSpace: "nowrap" }}>
            {after && <span className={w.loop ? "mfig-wire" : "mfig-muted"} style={{ fontSize: 12 }}>{after}</span>}
            {w.out && <Arrow />}
            {w.out && <span className="mfig-muted" style={{ fontSize: 12.5, marginLeft: -1 }}>{w.out}</span>}
          </span>
        )}
      </div>
    );
  };

  const legend = Object.keys(styles).filter((k) => k !== "edge" && routed.some((e) => e.kind === k));
  const head = { paddingBottom: 8, borderBottom: "1px solid var(--fig-rule)", fontSize: 12, color: "var(--fig-muted)" };

  const cells = [
    <div key="h0" style={{ ...head, paddingLeft: G }}>Node</div>,
    <div key="h1" style={{ ...head, paddingLeft: PAD }}>Walks</div>,
    <div key="h2" style={{ ...head, paddingLeft: PAD }}>State kept</div>,
  ];
  nodes.forEach((n, i) => {
    const pt = rowTop(i);
    const keeps = n.keeps && n.keeps.length ? n.keeps : null;
    cells.push(
      <div key={"n" + i} style={{ position: "relative", minHeight: pt + PH + rowBottom(i) }}>
        {connectors(i)}
        <span className="mfig-node" data-role={n.role || "ctl"}
          style={{ position: "absolute", left: G, top: pt, width: pillW, height: PH, boxSizing: "border-box", padding: 0 }}>
          {n.name}
        </span>
      </div>,
      <div key={"w" + i} style={{ display: "flex", flexWrap: "wrap", alignContent: "flex-start", columnGap: 10, rowGap: 6, padding: `${pt}px 0 ${rowBottom(i)}px ${PAD}px` }}>
        {(n.walks || []).map((w, j) => walk(w, n.role, j))}
      </div>,
      <div key={"k" + i} style={{ padding: `${pt + 5}px 0 ${rowBottom(i)}px ${PAD}px`, fontSize: 12.5, lineHeight: "18px" }}>
        {keeps ? keeps.map((s) => <div key={s} style={{ whiteSpace: "nowrap" }}>{s}</div>) : <div className="mfig-muted">none</div>}
      </div>
    );
  });

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <div style={{ display: "grid", gridTemplateColumns: `${nodeCol}px minmax(0, 1fr) max-content` }}>
          {cells}
        </div>
        {legend.length > 0 && (
          <div className="mfig-muted" style={{ display: "flex", gap: 16, fontSize: 12, marginTop: 16 }}>
            {legend.map((k) => (
              <span key={k} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <svg width="22" height="6" viewBox="0 0 22 6" aria-hidden="true" style={{ display: "block" }}>
                  <line x1="0" y1="3" x2="22" y2="3" stroke="var(--fig-wire)" strokeWidth={B} strokeDasharray={styles[k].dash} />
                </svg>
                {k === "stream" ? "streaming edge" : "signal kept for a later walk"}
              </span>
            ))}
          </div>
        )}
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
