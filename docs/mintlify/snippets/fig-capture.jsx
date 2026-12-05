// Padding to a captured bucket, and a step that fits none, for Batch, capture and place:
//
//   <CaptureFigure caption="..." />
//
// The runner replays the tightest captured bucket that fits a batch (select_bucket in
// mstar/engine/accelerator_graph_runner.py) and pads the rest with padding rows, which
// address the resource's sink. A step with more tokens than the largest captured token
// bucket gets no bucket and runs eagerly. The bucket ladders are examples. Mintlify
// evaluates each snippet on its own, so the geometry sits inside the component. Styles
// are in style.css (.mfig).

export const CaptureFigure = ({ caption }) => {
  const W = 471, RH = 22, RG = 6, HEAD = 6.5, GAP = 6;
  const mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  const wireTint = "color-mix(in srgb, var(--fig-wire) 12%, transparent)";

  const chips = (values, width, chosen, label, top, key) => {
    const out = [];
    let right = W;
    [...values].reverse().forEach((v) => {
      const on = v === chosen;
      out.push(
        <g key={key + v}>
          <rect x={right - width + 0.5} y={top + 0.5} width={width - 1} height={21} rx="4"
            fill={on ? wireTint : "none"} stroke={on ? "var(--fig-wire)" : "var(--fig-rule)"} />
          <text x={right - width / 2} y={top + 15} textAnchor="middle" fontFamily={mono} fontSize="12"
            fill={on ? "var(--fig-ink)" : "var(--fig-muted)"}>{v}</text>
        </g>
      );
      right -= width + 4;
    });
    out.push(<text key={key + "l"} x={right - 4} y={top + 15.5} textAnchor="end" fontSize="12.5" fill="var(--fig-muted)">{label}</text>);
    return out;
  };
  const hArrow = (xa, xb, y, key) => (
    <g key={key}>
      <line x1={xa} y1={y} x2={xb - HEAD} y2={y} stroke="var(--fig-wire)" strokeWidth="1.25" />
      <path d={`M${xb} ${y} L${xb - HEAD} ${y - 3.25} L${xb - HEAD} ${y + 3.25} Z`} fill="var(--fig-wire)" />
    </g>
  );

  // Rows of equal length: three requests replay the bucket of 4.
  const bx = 100, bw = 150, rows0 = 48;
  const rowY = (i) => rows0 + i * (RH + RG);
  const rows = ["request A", "request B", "request C", "padding"];
  const encTop = rows0 - 8, encBottom = rowY(3) + RH + 8;
  const padMid = rowY(3) + RH / 2;
  const encRight = bx + bw + 8;
  const sinkX = encRight + GAP + 30 + GAP, sinkW = 44;

  // Packed tokens: 2,600 tokens, past the largest bucket of 2048.
  const P = encBottom + 34, tok = 0.1, barY = P + 52;
  const segs = [["A", 1400], ["B", 800], ["C", 400]];
  const tick = bx + 2048 * tok;
  const barEnd = bx + 2600 * tok;

  let acc = 0;
  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${barY + RH + 1}`} width="100%" role="img"
          aria-label="Three requests with rows of equal length replay the captured bucket of 4 out of 1, 2, 4 and 8, with one padding row that points at the sink. A packed step of 2,600 tokens is longer than the largest token bucket, 2048, so it runs eagerly."
          style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          <text x="0" y="15.5" fontSize="13.5" fontWeight="600" fill="var(--fig-ink)">Rows of equal length</text>
          {chips([1, 2, 4, 8], 24, 4, "captured batch sizes", 0, "b")}

          <rect x={bx - 8 + 0.5} y={encTop + 0.5} width={bw + 16 - 1} height={encBottom - encTop - 1} rx="7"
            fill="none" stroke="var(--fig-wire)" />
          <text x={encRight + 8} y={rowY(0) + RH / 2 + 4.5} fontSize="12.5" fill="var(--fig-wire)">bucket 4</text>
          {rows.map((name, i) => {
            const pad = i === 3;
            return (
              <g key={name}>
                <text x={bx - 16} y={rowY(i) + RH / 2 + 4.5} textAnchor="end" fontSize="12.5"
                  fill={pad ? "var(--fig-muted)" : "var(--fig-ink)"}>{name}</text>
                <rect x={bx + 0.5} y={rowY(i) + 0.5} width={bw - 1} height={RH - 1} rx="4"
                  fill={pad ? "none" : "var(--fig-llm-tint)"} stroke={pad ? "var(--fig-ctl)" : "var(--fig-llm)"}
                  strokeDasharray={pad ? "4 3" : undefined} />
              </g>
            );
          })}
          {hArrow(encRight + GAP, sinkX - GAP, padMid, "sink")}
          <rect x={sinkX + 0.5} y={padMid - 12 + 0.5} width={sinkW - 1} height={23} rx="5"
            fill="var(--fig-ctl-tint)" stroke="var(--fig-ctl)" />
          <text x={sinkX + sinkW / 2} y={padMid + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-ink)">sink</text>
          <text x={sinkX + sinkW + 10} y={padMid - 3.5} fontSize="12" fill="var(--fig-muted)">a spare slot</text>
          <text x={sinkX + sinkW + 10} y={padMid + 12} fontSize="12" fill="var(--fig-muted)">no request owns</text>

          <line x1="0" y1={P - 17.5} x2={W} y2={P - 17.5} stroke="var(--fig-rule)" />
          <text x="0" y={P + 15.5} fontSize="13.5" fontWeight="600" fill="var(--fig-ink)">Packed tokens</text>
          {chips([256, 512, 1024, 2048], 42, null, "token buckets", P, "p")}

          <text x={bx - 16} y={barY + RH / 2 + 4.5} textAnchor="end" fontSize="12.5" fill="var(--fig-ink)">2,600 tokens</text>
          {segs.map(([name, n]) => {
            const x0 = bx + acc * tok;
            acc += n;
            return (
              <g key={name}>
                <rect x={x0 + 0.5} y={barY + 0.5} width={n * tok - 1} height={RH - 1} rx="4"
                  fill="var(--fig-llm-tint)" stroke="var(--fig-llm)" />
                <text x={x0 + (n * tok) / 2} y={barY + RH / 2 + 4.25} textAnchor="middle" fontSize="12" fill="var(--fig-muted)">{name}</text>
              </g>
            );
          })}
          <line x1={tick} y1={barY - 8} x2={tick} y2={barY + RH} stroke="var(--fig-wire)" strokeWidth="1.25" strokeDasharray="3 2.5" />
          <text x={tick} y={barY - 13} textAnchor="middle" fontSize="12" fill="var(--fig-wire)">largest bucket</text>
          <text x={barEnd + 10} y={barY + RH / 2 + 4.5} fontSize="12.5" fill="var(--fig-ink)">runs eagerly</text>
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
