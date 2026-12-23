// Four BAGEL deployments from the configs directory, one at a time, for Why M* and
// Configure a deployment:
//
//   <PlacementFigure caption="..." />
//
// Each placement is the node_groups block of its YAML file, shown beside the GPUs it
// fills. Rank n runs on GPU n when every GPU is visible, so each box names both.
// graph_walks lists go one item per line so the longest fits the column. Mintlify
// evaluates each snippet on its own, so the data sits inside the component. Styles
// are in style.css (.mfig).

export const PlacementFigure = ({ caption }) => {
  const encoders = [["vit_encoder", "enc"], ["vae_encoder", "enc"], ["vae_decoder", "dec"]];
  const configs = [
    {
      key: "single",
      label: "One GPU",
      file: "bagel_single_gpu.yaml",
      gpus: [[...encoders, ["LLM", "llm"]], [], []],
      notes: [null, null, null],
      yaml: [
        "node_groups:",
        "  - node_names: [vit_encoder]",
        "    ranks: [0]",
        "  - node_names: [vae_encoder, vae_decoder]",
        "    ranks: [0]",
        "  - node_names: [LLM]",
        "    ranks: [0]",
      ],
    },
    {
      key: "split",
      label: "LLM on its own GPU",
      file: "bagel.yaml",
      gpus: [encoders, [["LLM", "llm"]], []],
      notes: [null, null, null],
      yaml: [
        "node_groups:",
        "  - node_names: [vit_encoder]",
        "    ranks: [0]",
        "  - node_names: [vae_encoder, vae_decoder]",
        "    ranks: [0]",
        "  - node_names: [LLM]",
        "    ranks: [1]",
      ],
    },
    {
      key: "pd",
      label: "Prefill and decode apart",
      file: "bagel_pd_disaggregated.yaml",
      gpus: [[...encoders, ["LLM", "llm"]], [["LLM", "llm"]], []],
      notes: ["LLM runs the prefill walks", "LLM runs decode and denoise", null],
      yaml: [
        "node_groups:",
        "  - node_names: [vit_encoder]",
        "    ranks: [0]",
        "  - node_names: [vae_encoder, vae_decoder]",
        "    ranks: [0]",
        "  - node_names: [LLM]",
        "    ranks: [0]",
        "    graph_walks:",
        "      - prefill_text",
        "      - prefill_vit",
        "      - prefill_vae",
        "  - node_names: [LLM]",
        "    ranks: [1]",
        "    graph_walks:",
        "      - decode",
        "      - image_gen",
        "      - image_gen_head",
        "      - image_gen_guided2",
        "      - image_gen_guided3",
      ],
    },
    {
      key: "cfg",
      label: "One GPU per guidance branch",
      file: "bagel_cfg_parallel.yaml",
      gpus: [[...encoders, ["LLM", "llm"], ["combine_cfg", "ctl"]], [["LLM_cfg_text", "llm"]], [["LLM_cfg_img", "llm"]]],
      notes: [null, "text-guidance branch", "image-guidance branch"],
      yaml: [
        "node_groups:",
        "  - node_names: [vit_encoder]",
        "    ranks: [0]",
        "  - node_names: [vae_encoder, vae_decoder]",
        "    ranks: [0]",
        "  - node_names: [LLM, combine_cfg]",
        "    ranks: [0]",
        "  - node_names: [LLM_cfg_text]",
        "    ranks: [1]",
        "    graph_walks:",
        "      - image_gen_cfg2",
        "      - image_gen_cfg3",
        "  - node_names: [LLM_cfg_img]",
        "    ranks: [2]",
        "    graph_walks:",
        "      - image_gen_cfg3",
      ],
    },
  ];
  const [which, setWhich] = useState("single");
  const config = configs.find((c) => c.key === which);

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <div className="mfig-controls" role="group" aria-label="Deployment" style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}>
          {configs.map((c) => (
            <button
              key={c.key}
              type="button"
              className="mfig-button"
              aria-pressed={c.key === which}
              onClick={() => setWhich(c.key)}
            >
              {c.label}
            </button>
          ))}
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 12 }}>
          {config.gpus.map((nodes, gpu) => (
            <div
              key={gpu}
              style={{
                minHeight: 168,
                padding: "12px 12px 14px",
                border: nodes.length ? "1px solid var(--fig-rule)" : "1px dashed var(--fig-rule)",
                borderRadius: 10,
              }}
            >
              <div className={nodes.length ? "" : "mfig-muted"} style={{ fontSize: 13, fontWeight: 600, marginBottom: 10 }}>
                rank {gpu}<span className="mfig-muted" style={{ fontWeight: 400 }}> · GPU {gpu}</span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 6 }}>
                {nodes.map(([name, role]) => (
                  <span key={name} className="mfig-node" data-role={role}>{name}</span>
                ))}
                {!nodes.length && <span className="mfig-muted" style={{ fontSize: 12.5 }}>unused</span>}
              </div>
              {config.notes[gpu] && (
                <div className="mfig-muted" style={{ fontSize: 12.5, marginTop: 10 }}>{config.notes[gpu]}</div>
              )}
            </div>
          ))}
        </div>
        <div style={{ marginTop: 18 }}>
          <div className="mfig-muted mfig-mono" style={{ fontSize: 12, marginBottom: 6 }}>node_groups in configs/{config.file}</div>
          <pre
            className="mfig-mono"
            style={{
              margin: 0,
              padding: "10px 12px",
              border: "1px solid var(--fig-rule)",
              borderRadius: 8,
              background: "transparent",
              color: "var(--fig-ink)",
              fontSize: 12,
              lineHeight: 1.55,
              overflowX: "auto",
            }}
          >
            {config.yaml.join("\n")}
          </pre>
        </div>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
