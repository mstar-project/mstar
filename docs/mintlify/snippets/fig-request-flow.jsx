// A request's path through M*'s processes, for How a request runs:
//
//   <RequestFlowFigure caption="..." />
//
// Mintlify evaluates each snippet on its own, so the geometry sits inside the
// component. Styles are in style.css (.mfig).

export const RequestFlowFigure = ({ caption }) => {
  const W = 480, BW = 150, BH = 36, GAP = 44, TOP = 4;
  const x0 = (W - BW) / 2, x1 = x0 + BW;
  const boxes = ["Client", "Rust frontend", "Python API server", "Conductor", "GPU workers"];
  const down = ["HTTP or WebSocket", "local bridge", "request", "start a walk"];
  const up = ["response", "chunks", null, null];
  const top = (i) => TOP + i * (BH + GAP);
  const mid = (i) => top(i) + BH / 2;
  const xd = x0 + 50, xu = x1 - 50, pad = 5, head = 6.5;
  const H = top(boxes.length - 1) + BH + TOP;
  const vArrow = (x, ya, yb, key) => {
    const dir = yb > ya ? 1 : -1;
    return (
      <g key={key}>
        <line x1={x} y1={ya} x2={x} y2={yb - dir * head} stroke="var(--fig-wire)" strokeWidth="1.25" />
        <path d={`M${x} ${yb} L${x - 3.25} ${yb - dir * head} L${x + 3.25} ${yb - dir * head} Z`} fill="var(--fig-wire)" />
      </g>
    );
  };
  const xr = x1 + 34, r = 8, yg = mid(4), ya = mid(2);

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="A request goes from the client to the Rust frontend, the Python API server, the conductor and the GPU workers. Result tensors go from the GPU workers back to the API server without passing through the conductor." style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          {boxes.map((name, i) => {
            const gpu = name === "GPU workers";
            return (
              <g key={name}>
                <rect x={x0 + 0.5} y={top(i) + 0.5} width={BW - 1} height={BH - 1} rx="6"
                  fill={gpu ? "var(--fig-llm-tint)" : "var(--fig-ctl-tint)"} stroke={gpu ? "var(--fig-llm)" : "var(--fig-ctl)"} strokeWidth="1" />
                <text x={W / 2} y={mid(i) + 5} textAnchor="middle" fill="var(--fig-ink)" fontWeight="500">{name}</text>
              </g>
            );
          })}
          {down.map((label, i) => (
            <g key={label}>
              {vArrow(xd, top(i) + BH + pad, top(i + 1) - pad, `d${i}`)}
              <text x={xd - 10} y={(top(i) + BH + top(i + 1)) / 2 + 4.5} textAnchor="end" fill="var(--fig-muted)" fontSize="12.5">{label}</text>
            </g>
          ))}
          {up.map((label, i) => label && (
            <g key={label}>
              {vArrow(xu, top(i + 1) - pad, top(i) + BH + pad, `u${i}`)}
              <text x={xu + 10} y={(top(i) + BH + top(i + 1)) / 2 + 4.5} fill="var(--fig-muted)" fontSize="12.5">{label}</text>
            </g>
          ))}
          <path d={`M${x1 + pad} ${yg} L${xr - r} ${yg} Q${xr} ${yg} ${xr} ${yg - r} L${xr} ${ya + r} Q${xr} ${ya} ${xr - r} ${ya} L${x1 + pad + head} ${ya}`}
            fill="none" stroke="var(--fig-wire)" strokeWidth="1.25" />
          <path d={`M${x1 + pad} ${ya} L${x1 + pad + head} ${ya - 3.25} L${x1 + pad + head} ${ya + 3.25} Z`} fill="var(--fig-wire)" />
          <text x={xr + 10} y={mid(3) - 3} fill="var(--fig-wire)" fontSize="12.5">result tensors</text>
          <text x={xr + 10} y={mid(3) + 14} fill="var(--fig-wire)" fontSize="12.5">skip the conductor</text>
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
