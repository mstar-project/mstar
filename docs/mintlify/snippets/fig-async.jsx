// Async scheduling with and without a host sync, for Implement nodes and walks:
//
//   <AsyncFigure caption="..." />
//
// The host prepares step N+1 (speculation, prepare_inputs and the launch, as in
// mstar/worker/step_pipeline.py) while the GPU runs step N. An .item() in preparation
// waits for every kernel already queued, so the host finishes preparing N+1 only after
// N ends and the GPU sits idle meanwhile. Durations are schematic. Mintlify evaluates
// each snippet on its own, so the geometry sits inside the component. Styles are in
// style.css (.mfig).

export const AsyncFigure = ({ caption }) => {
  const W = 471, X0 = 52, LH = 26, STEP = 152;
  const PREP0 = 16, CALL = 20, REST = 96;
  const mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  const x = (t) => X0 + t;

  const block = (a, b, y, label, role, key) => (
    <g key={key}>
      <rect x={x(a) + 1.5} y={y + 0.5} width={b - a - 3} height={LH - 1} rx="5"
        fill={`var(--fig-${role}-tint)`} stroke={`var(--fig-${role})`} strokeWidth="1" />
      <text x={x((a + b) / 2)} y={y + LH / 2 + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-ink)">{label}</text>
    </g>
  );
  const lanes = (top) => [
    <text key="h" x="0" y={top + LH / 2 + 4.5} fontSize="13" fill="var(--fig-ink)">Host</text>,
    <text key="g" x="0" y={top + 34 + LH / 2 + 4.5} fontSize="13" fill="var(--fig-ink)">GPU</text>,
  ];

  const A = 28, B = 142;
  const hostB = B, gpuB = B + 34;
  const waitEnd = STEP;

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${gpuB + LH + 5}`} width="100%" role="img"
          aria-label="Two timelines. Without a sync, the host prepares step N+1 while the GPU runs step N, and step N+1 starts right after step N. With .item() in preparation, the host waits until step N ends, then finishes preparing step N+1 while the GPU sits idle."
          style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          <text x="0" y={A - 12} fontSize="13.5" fontWeight="600" fill="var(--fig-ink)">No sync in preparation</text>
          {lanes(A)}
          {block(PREP0, PREP0 + CALL + REST, A, "prepare N+1", "ctl", "ap")}
          {block(0, STEP, A + 34, "step N", "llm", "an")}
          {block(STEP, 2 * STEP, A + 34, "step N+1", "llm", "an1")}

          <text x="0" y={B - 12} fontSize="13.5" fontWeight="600" fill="var(--fig-ink)">
            <tspan fontFamily={mono} fontSize="12.5">.item()</tspan> in preparation
          </text>
          {lanes(B)}
          <rect x={x(PREP0) + 2} y={hostB + 1} width={CALL - 1.5} height={LH - 2} fill="var(--fig-ctl-tint)" />
          <rect x={x(waitEnd)} y={hostB + 1} width={REST - 2} height={LH - 2} fill="var(--fig-ctl-tint)" />
          <rect x={x(PREP0) + 1.5} y={hostB + 0.5} width={waitEnd + REST - PREP0 - 3} height={LH - 1} rx="5"
            fill="none" stroke="var(--fig-ctl)" strokeWidth="1" />
          <line x1={x(PREP0 + CALL) + 0.5} y1={hostB + 1} x2={x(PREP0 + CALL) + 0.5} y2={hostB + LH - 1}
            stroke="var(--fig-ctl)" strokeDasharray="3 2.5" />
          <text x={x((PREP0 + CALL + waitEnd) / 2)} y={hostB + LH / 2 + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-muted)">
            <tspan fontFamily={mono} fontSize="12">.item()</tspan> waits
          </text>
          <text x={x(waitEnd + REST / 2)} y={hostB + LH / 2 + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-ink)">prepare N+1</text>

          {block(0, STEP, gpuB, "step N", "llm", "bn")}
          <rect x={x(STEP) + 1.5} y={gpuB + 0.5} width={REST - 3} height={LH - 1} rx="5"
            fill="none" stroke="var(--fig-rule)" strokeDasharray="4 3" />
          <text x={x(STEP + REST / 2)} y={gpuB + LH / 2 + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-muted)">idle</text>
          {block(STEP + REST, 2 * STEP + REST, gpuB, "step N+1", "llm", "bn1")}

          <line x1={x(waitEnd)} y1={hostB - 4} x2={x(waitEnd)} y2={gpuB + LH + 4}
            stroke="var(--fig-wire)" strokeWidth="1.25" strokeDasharray="3 3" />
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
