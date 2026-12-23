// One streamed request across the server, with the request-stage histograms, for
// Monitor a deployment:
//
//   <StagesFigure caption="..." />
//
// Each bracket spans the two timestamps its histogram subtracts in
// mstar/observability/metrics.py (record): submission (recv_time), the data worker's
// handoff, the conductor's arrival and ingest (dispatch), the conductor's finish, and the
// request leaving the API server. The first result chunk to reach the API server ends
// time to first output. Durations are schematic. Dashed blocks are waits in a queue.
// Mintlify evaluates each snippet on its own, so the geometry sits inside the component.
// Styles are in style.css (.mfig).

export const StagesFigure = ({ caption }) => {
  const W = 471, X0 = 104, RH = 22, PITCH = 30, ROW0 = 38;
  const t = { sub: 14, pick: 42, hand: 100, arrive: 104, dispatch: 156, done: 300, leave: 344, out: 362 };
  const chunks = [196, 228, 260, 292];
  const x = (v) => X0 + v;
  const rowY = (i) => ROW0 + i * PITCH;
  const rows = ["Frontend", "Data worker", "Conductor", "Engine workers", "API server"];
  const lastRow = rowY(rows.length - 1) + RH;

  const block = (a, b, i, role, dashed, key) => (
    <rect key={key} x={x(a) + 1} y={rowY(i) + 0.5} width={b - a - 2} height={RH - 1} rx="4"
      fill={dashed ? "none" : `var(--fig-${role}-tint)`} stroke={`var(--fig-${role})`}
      strokeDasharray={dashed ? "4 3" : undefined} />
  );
  // A bracket over [a, b]: its line at y, its ends turned toward the rows.
  const bracket = (a, b, y, dir, label, key) => {
    const xa = x(a) + 1.5, xb = x(b) - 1.5;
    return (
      <g key={key}>
        <path d={`M${xa} ${y + 5 * dir} L${xa} ${y} L${xb} ${y} L${xb} ${y + 5 * dir}`}
          fill="none" stroke="var(--fig-muted)" strokeWidth="1" />
        <text x={(xa + xb) / 2} y={dir > 0 ? y - 6 : y + 15} textAnchor="middle" fontSize="12.5" fill="var(--fig-ink)">{label}</text>
      </g>
    );
  };
  const top = 22, b1 = lastRow + 12, b2 = b1 + 30;

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${b2 + 20}`} width="100%" role="img"
          aria-label="A request's timeline across the frontend, data worker, conductor, engine workers and API server. Preprocess runs from submission to the data worker's handoff. Queue runs from conductor intake to dispatch. Engine runs from dispatch to completion on the conductor. Delivery runs from completion to the result leaving the API server. Time to first output ends when the first result chunk reaches the API server, and end-to-end spans submission to the result leaving the API server."
          style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          {bracket(t.sub, t.hand, top, 1, "preprocess", "pre")}
          {bracket(t.arrive, t.dispatch, top, 1, "queue", "q")}
          {bracket(t.dispatch, t.done, top, 1, "engine", "eng")}
          {bracket(t.done, t.leave, top, 1, "delivery", "del")}

          {rows.map((name, i) => (
            <text key={name} x="0" y={rowY(i) + RH / 2 + 4.5} fontSize="13" fill="var(--fig-ink)">{name}</text>
          ))}
          {block(0, t.sub, 0, "ctl", false, "f0")}
          {block(t.leave, t.out, 0, "ctl", false, "f1")}
          {block(t.sub, t.pick, 1, "ctl", true, "dq")}
          {block(t.pick, t.hand, 1, "ctl", false, "dw")}
          {block(t.arrive, t.dispatch, 2, "ctl", true, "cq")}
          {block(t.dispatch, t.done, 3, "llm", false, "ew")}
          {chunks.map((c) => (
            <rect key={"c" + c} x={x(c) - 1.5} y={rowY(4) + 0.5} width="3" height={RH - 1} rx="1" fill="var(--fig-llm)" />
          ))}
          <text x={x(chunks[0]) - 9} y={rowY(4) + RH / 2 + 4.25} textAnchor="end" fontSize="12" fill="var(--fig-muted)">result chunks</text>
          {block(t.done, t.leave, 4, "ctl", false, "dl")}

          {bracket(t.sub, chunks[0], b1, -1, "time to first output", "ttfo")}
          {bracket(t.sub, t.leave, b2, -1, "end-to-end", "e2e")}
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
