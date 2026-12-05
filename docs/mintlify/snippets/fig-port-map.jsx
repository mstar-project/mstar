// What a port consists of and what each piece becomes at runtime, for Port a model:
//
//   <PortMapFigure caption="..." />
//
// Rows follow the page: the Model class hooks that describe the graph (process_prompt,
// get_graph_walk_graphs, walk_plan), declare_state and get_submodule, then the
// NodeSubmodule for each node, the MODEL_REGISTRY entry and the deployment's node_groups.
// Mintlify evaluates each snippet on its own, so the geometry sits inside the component.
// Styles are in style.css (.mfig).

export const PortMapFigure = ({ caption }) => {
  const W = 471, PH = 28, LH = 17, GAP = 6, HEAD = 6.5;
  const LX = 70, BX = 77, PX = 84, PW = 166, AX0 = PX + PW + GAP, TX = 284, AX1 = TX - GAP;
  const mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  const callTint = "color-mix(in srgb, var(--fig-wire) 12%, transparent)";
  const rows = [
    { code: ["process_prompt", "get_graph_walk_graphs", "walk_plan"], runtime: ["Nodes and walks"] },
    { code: ["declare_state"], runtime: ["State the engine allocates"] },
    { code: ["get_submodule"], runtime: ["Weights on the node’s GPUs"] },
    { code: ["NodeSubmodule"], runtime: ["The forward each node runs"], label: "Per node", gap: 16 },
    { code: ["MODEL_REGISTRY"], runtime: ["A name for ", { mono: "mstar serve" }], label: "Registration" },
    { code: ["node_groups"], runtime: ["The GPUs each node runs on"], label: "Deployment" },
  ];
  let y = 38;
  const laid = rows.map((r) => {
    y += r.gap ? r.gap - 8 : 0;
    const h = r.code.length > 1 ? r.code.length * LH + 10 : PH;
    const out = { ...r, top: y, h, mid: y + h / 2 };
    y += h + 8;
    return out;
  });
  const H = y - 8 + 1;
  const cls = laid.slice(0, 3);
  const clsTop = cls[0].top, clsBottom = cls[2].top + cls[2].h;

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
          aria-label="Left, what a port contains: the Model class hooks process_prompt, get_graph_walk_graphs and walk_plan, then declare_state and get_submodule; a NodeSubmodule per node; the MODEL_REGISTRY entry; and node_groups in the deployment YAML. Right, what each becomes at runtime: nodes and walks, state the engine allocates, weights on the node's GPUs, the forward each node runs, a name for mstar serve, and the GPUs each node runs on."
          style={{ display: "block", maxWidth: W, margin: "0 auto", fontSize: 14 }}>
          <text x={PX} y="13" fontSize="12" fill="var(--fig-muted)">You write</text>
          <text x={TX} y="13" fontSize="12" fill="var(--fig-muted)">At runtime</text>
          <line x1="0" y1="24.5" x2={W} y2="24.5" stroke="var(--fig-rule)" />

          <path d={`M${BX + 4} ${clsTop + 0.5} L${BX} ${clsTop + 0.5} L${BX} ${clsBottom - 0.5} L${BX + 4} ${clsBottom - 0.5}`}
            fill="none" stroke="var(--fig-rule)" strokeWidth="1.25" />
          <text x={LX} y={(clsTop + clsBottom) / 2 + 4.5} textAnchor="end" fontSize="12" fill="var(--fig-muted)">Model class</text>

          {laid.map((r) => (
            <g key={r.code[0]}>
              {r.label && (
                <text x={LX} y={r.mid + 4.5} textAnchor="end" fontSize="12" fill="var(--fig-muted)">{r.label}</text>
              )}
              <rect x={PX + 0.5} y={r.top + 0.5} width={PW - 1} height={r.h - 1} rx="6"
                fill={callTint} stroke="var(--fig-wire)" strokeWidth="1" />
              {r.code.map((c, j) => (
                <text key={c} x={PX + 9} y={r.code.length > 1 ? r.top + 5 + LH * j + 12.5 : r.mid + 4.25}
                  fontFamily={mono} fontSize="12" fill="var(--fig-ink)">{c}</text>
              ))}
              <line x1={AX0} y1={r.mid} x2={AX1 - HEAD} y2={r.mid} stroke="var(--fig-wire)" strokeWidth="1.25" />
              <path d={`M${AX1} ${r.mid} L${AX1 - HEAD} ${r.mid - 3.25} L${AX1 - HEAD} ${r.mid + 3.25} Z`} fill="var(--fig-wire)" />
              <text x={TX} y={r.mid + 4.5} fontSize="13" fill="var(--fig-ink)">
                {r.runtime.map((p, j) => (typeof p === "string"
                  ? <tspan key={j}>{p}</tspan>
                  : <tspan key={j} fontFamily={mono} fontSize="12">{p.mono}</tspan>))}
              </text>
            </g>
          ))}
        </svg>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
