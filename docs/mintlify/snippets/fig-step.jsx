// One decode step of one node, host and GPU, for Port a model:
//
//   <StepFigure caption="..." />
//
// The order is the GPU thread's (GpuStepBody in mstar/worker/step_executor.py):
// prepare_inputs, then Engine.exec's declare_step, admit and plan, preprocess, the forward
// (a captured replay or the eager forward or forward_batched) and commit, then each row's
// postprocess. The main loop (mstar/worker/step_pipeline.py) then launches the speculated
// step N+1 on the GPU thread and only afterwards waits for step N's kernels and runs
// check_stop on host copies of its outputs. Durations are schematic. Mintlify evaluates
// each snippet on its own, so the geometry sits inside the component. Styles are in
// style.css (.mfig).

export const StepFigure = ({ caption }) => {
  const W = 471, PH = 28, STEP = 34, Y0 = 36, GAP = 6, HEAD = 6.5;
  const HW = 128, NX = HW + 12, GX = 371, GW = W - GX;
  const mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  const top = (i) => Y0 + i * STEP;
  const mid = (i) => top(i) + PH / 2;
  const host = [
    ["prepare_inputs", "once per row"],
    ["declare_step", "the engine admits and plans the step"],
    ["preprocess", "builds the batch’s input tensors"],
    ["forward", null],
    ["postprocess", "once per row"],
    [null, "prepare_inputs through forward"],
    ["check_stop", "reads step N’s outputs on the host"],
  ];
  const H = top(6) + PH + 1;
  const bar = (y0, y1, label, key) => (
    <g key={key}>
      <rect x={GX + 0.5} y={y0 + 0.5} width={GW - 1} height={y1 - y0 - 1} rx="5"
        fill="var(--fig-llm-tint)" stroke="var(--fig-llm)" strokeWidth="1" />
      <text x={GX + GW / 2} y={(y0 + y1) / 2 + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-ink)">{label}</text>
    </g>
  );
  const ax0 = HW + GAP, ax1 = GX - GAP, ay = mid(3);

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
          aria-label="Top to bottom on the host: prepare_inputs, declare_step, preprocess, forward, postprocess, then step N+1's prepare_inputs through forward, then check_stop for step N. The forward launches step N on the GPU, which runs it after step N-1. check_stop runs once step N has finished, while the GPU runs step N+1."
          style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          <text x="0" y="13" fontSize="12" fill="var(--fig-muted)">Host</text>
          <text x={GX} y="13" fontSize="12" fill="var(--fig-muted)">GPU</text>
          <line x1="0" y1="24.5" x2={W} y2="24.5" stroke="var(--fig-rule)" />

          {host.map(([name, note], i) => (
            <g key={i}>
              {name ? (
                <g>
                  <rect x="0.5" y={top(i) + 0.5} width={HW - 1} height={PH - 1} rx="6"
                    fill="var(--fig-ctl-tint)" stroke="var(--fig-ctl)" strokeWidth="1" />
                  <text x={HW / 2} y={mid(i) + 4.25} textAnchor="middle" fontFamily={mono} fontSize="12" fill="var(--fig-ink)">{name}</text>
                </g>
              ) : (
                <g>
                  <rect x="0.5" y={top(i) + 0.5} width={HW - 1} height={PH - 1} rx="6"
                    fill="none" stroke="var(--fig-ctl)" strokeWidth="1" strokeDasharray="4 3" />
                  <text x={HW / 2} y={mid(i) + 4.25} textAnchor="middle" fontSize="12.5" fill="var(--fig-muted)">step N+1</text>
                </g>
              )}
              {note && (
                <text x={NX} y={mid(i) + 4.25} fontSize="12.5" fill="var(--fig-muted)">
                  {name ? note : <tspan fontFamily={mono} fontSize="12">{note.split(" through ")[0]}</tspan>}
                  {!name && <tspan> through </tspan>}
                  {!name && <tspan fontFamily={mono} fontSize="12">{note.split(" through ")[1]}</tspan>}
                </text>
              )}
            </g>
          ))}

          <line x1={ax0} y1={ay} x2={ax1 - HEAD} y2={ay} stroke="var(--fig-wire)" strokeWidth="1.25" />
          <path d={`M${ax1} ${ay} L${ax1 - HEAD} ${ay - 3.25} L${ax1 - HEAD} ${ay + 3.25} Z`} fill="var(--fig-wire)" />
          <text x={(ax0 + ax1) / 2} y={ay - 6} textAnchor="middle" fontSize="12.5" fill="var(--fig-muted)">
            or <tspan fontFamily={mono} fontSize="12" fill="var(--fig-ink)">forward_batched</tspan>
          </text>
          <text x={(ax0 + ax1) / 2} y={ay + 15} textAnchor="middle" fontSize="12.5" fill="var(--fig-muted)">eager, or a captured replay</text>

          {bar(Y0, top(3) - 4, "step N−1", "b0")}
          {bar(top(3), top(6) - 4, "step N", "b1")}
          {bar(top(6), top(6) + PH, "step N+1", "b2")}
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
