// Orpheus's two partitions, for How a request runs:
//
//   <PartitionsFigure caption="..." />
//
// Names come from mstar/model/orpheus/orpheus_model.py: get_partitions puts the walks
// prefill and decode in partition LLM and snac_chunk in partition SNAC, walk_plan orders
// them, and get_graph_walk_graphs gives both LLM walks a StreamingGraphEdge named
// new_token to snac_decoder, which emits audio_chunk to the client. Mintlify evaluates
// each snippet on its own, so the geometry sits inside the component. Styles are in
// style.css (.mfig).

export const PartitionsFigure = ({ caption }) => {
  const W = 471, PH = 28, R = 6, HEAD = 6.5, GAP = 6;
  const mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  const llmTop = 0.5, llmH = 96;
  const snacTop = 148.5, snacH = 114;
  const pillY = (top) => top + 43.5;
  const prefill = { x: 96, w: 70 };
  const decode = { x: 198, w: 64 };
  const snac = { x: 96, w: decode.x + decode.w - 96 };
  const cx = (p) => p.x + p.w / 2;

  const hArrow = (xa, xb, y, key) => (
    <g key={key}>
      <line x1={xa} y1={y} x2={xb - HEAD} y2={y} stroke="var(--fig-wire)" strokeWidth="1.25" />
      <path d={`M${xb} ${y} L${xb - HEAD} ${y - 3.25} L${xb - HEAD} ${y + 3.25} Z`} fill="var(--fig-wire)" />
    </g>
  );
  const vArrow = (x, ya, yb, key) => (
    <g key={key}>
      <line x1={x} y1={ya} x2={x} y2={yb - HEAD} stroke="var(--fig-wire)" strokeWidth="1.25" />
      <path d={`M${x} ${yb} L${x - 3.25} ${yb - HEAD} L${x + 3.25} ${yb - HEAD} Z`} fill="var(--fig-wire)" />
    </g>
  );
  const pill = (p, y, name, color, tint, dashed) => (
    <g key={name}>
      <rect x={p.x + 0.5} y={y + 0.5} width={p.w - 1} height={PH - 1} rx={R}
        fill={tint} stroke={color} strokeWidth="1" strokeDasharray={dashed ? "4 3" : undefined} />
      <text x={cx(p)} y={y + PH / 2 + 4.25} textAnchor="middle" fontFamily={mono} fontSize="12" fill="var(--fig-ink)">{name}</text>
    </g>
  );
  const box = (top, h, name, node) => (
    <g key={name}>
      <rect x="0.5" y={top} width={W - 1} height={h} rx="10" fill="none" stroke="var(--fig-rule)" />
      <text x="16" y={top + 25.5} fill="var(--fig-ink)" fontSize="13.5">
        <tspan fontWeight="600">Partition </tspan>
        <tspan fontFamily={mono} fontSize="12.5">{name}</tspan>
      </text>
      <text x={W - 16} y={top + 25.5} textAnchor="end" fill="var(--fig-muted)" fontSize="12.5">
        node <tspan fontFamily={mono} fontSize="12" fill="var(--fig-ink)">{node}</tspan>
      </text>
      <text x="16" y={pillY(top) + PH / 2 + 4.5} fill="var(--fig-muted)" fontSize="12.5">walk plan</text>
    </g>
  );

  const ly = pillY(llmTop), sy = pillY(snacTop);
  const mid = (llmTop + llmH + snacTop) / 2;
  const between = (cx(prefill) + cx(decode)) / 2;

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${snacTop + snacH + 0.5}`} width="100%" role="img"
          aria-label="Orpheus as two partitions. Partition LLM runs the walk prefill, then the walk decode, which loops once per token. Both walks send new_token over a streaming edge to partition SNAC, whose walk snac_chunk runs once per window and emits audio_chunk to the client."
          style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          {box(llmTop, llmH, "LLM", "LLM")}
          {pill(prefill, ly, "prefill", "var(--fig-llm)", "var(--fig-llm-tint)")}
          {hArrow(prefill.x + prefill.w + GAP, decode.x - GAP, ly + PH / 2, "plan")}
          {pill(decode, ly, "decode", "var(--fig-wire)", "var(--fig-llm-tint)", true)}
          <text x={decode.x + decode.w + 12} y={ly + PH / 2 + 4.5} fill="var(--fig-wire)" fontSize="12.5">loops once per token</text>

          {vArrow(cx(prefill), ly + PH + GAP, sy - GAP, "s1")}
          {vArrow(cx(decode), ly + PH + GAP, sy - GAP, "s2")}
          <text x={between} y={mid - 3} textAnchor="middle" fontFamily={mono} fontSize="12" fill="var(--fig-ink)">new_token</text>
          <text x={between} y={mid + 13} textAnchor="middle" fontSize="12" fill="var(--fig-muted)">streaming edge</text>

          {box(snacTop, snacH, "SNAC", "snac_decoder")}
          {pill(snac, sy, "snac_chunk", "var(--fig-dec)", "var(--fig-dec-tint)")}
          <text x={cx(snac)} y={sy + PH + 17} textAnchor="middle" fill="var(--fig-muted)" fontSize="12.5">once per window</text>
          {hArrow(snac.x + snac.w + GAP, snac.x + snac.w + GAP + 20, sy + PH / 2, "out")}
          <text x={snac.x + snac.w + 2 * GAP + 20} y={sy + PH / 2 + 4.25} fontSize="12.5" fill="var(--fig-muted)">
            <tspan fontFamily={mono} fontSize="12" fill="var(--fig-ink)">audio_chunk</tspan> to the client
          </text>
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
