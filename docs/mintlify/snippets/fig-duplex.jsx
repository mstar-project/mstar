// One user_interruption session and the intervals Full-Duplex-Bench times in it, for
// Evaluate a full-duplex model:
//
//   <DuplexFigure caption="..." />
//
// The official get_timing.py (run by benchmark/eval/suites/duplex_fdb.py) takes a stop
// interval wherever the user's and the model's speech overlap, and a response interval
// from the end of each user span to the model's next later start. Durations are
// schematic. Mintlify evaluates each snippet on its own, so the geometry sits inside the
// component. Styles are in style.css (.mfig).

export const DuplexFigure = ({ caption }) => {
  const W = 471, X0 = 56, TH = 24;
  const user = [["question", 0, 90], ["cuts in", 244, 320]];
  const model = [["reply", 122, 286], ["answer", 356, 414]];
  const stops = [[244, 286]];
  const responses = [[90, 122], [320, 356]];
  const x = (v) => X0 + v;
  const uY = 32, mY = 66;
  const bandTop = uY - 6, bandBottom = mY + TH + 6;
  const topY = 20, bottomY = bandBottom + 6;
  const band = "color-mix(in srgb, var(--fig-wire) 11%, transparent)";

  const speech = ([name, a, b], y, role) => (
    <g key={name}>
      <rect x={x(a) + 0.5} y={y + 0.5} width={b - a - 1} height={TH - 1} rx="5"
        fill={`var(--fig-${role}-tint)`} stroke={`var(--fig-${role})`} />
      <text x={x((a + b) / 2)} y={y + TH / 2 + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-ink)">{name}</text>
    </g>
  );
  const interval = ([a, b], dir, label, key) => {
    const y = dir > 0 ? topY : bottomY;
    return (
      <g key={key}>
        <rect x={x(a)} y={bandTop} width={b - a} height={bandBottom - bandTop} fill={band} />
        <path d={`M${x(a) + 0.5} ${y + 5 * dir} L${x(a) + 0.5} ${y} L${x(b) - 0.5} ${y} L${x(b) - 0.5} ${y + 5 * dir}`}
          fill="none" stroke="var(--fig-wire)" strokeWidth="1.25" />
        <text x={x((a + b) / 2)} y={dir > 0 ? y - 6 : y + 15} textAnchor="middle" fontSize="12.5" fill="var(--fig-ink)">{label}</text>
      </g>
    );
  };

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${bottomY + 20}`} width="100%" role="img"
          aria-label="A user_interruption session on two tracks. The user asks a question, the model replies, the user cuts in, the model stops and then answers. Response latency runs from the end of the question to the start of the reply, and from the end of the interruption to the start of the answer. Stop latency covers the overlap between the interruption and the reply."
          style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          {stops.map((s, i) => interval(s, 1, "stop latency", "s" + i))}
          {responses.map((r, i) => interval(r, -1, "response latency", "r" + i))}
          <text x="0" y={uY + TH / 2 + 4.5} fontSize="13" fill="var(--fig-ink)">User</text>
          <text x="0" y={mY + TH / 2 + 4.5} fontSize="13" fill="var(--fig-ink)">Model</text>
          {user.map((u) => speech(u, uY, "ctl"))}
          {model.map((m) => speech(m, mY, "llm"))}
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
