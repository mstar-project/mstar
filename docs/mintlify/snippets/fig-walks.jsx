// Two BAGEL requests as sequences of walks over the same nodes, for Why M*:
//
//   <WalksFigure caption="..." />
//
// Walk names and loop labels sit outside the flow, so every arrow has the same gap
// on both sides. Mintlify evaluates each snippet on its own, so the pieces sit inside
// the component. Styles are in style.css (.mfig).

export const WalksFigure = ({ caption }) => {
  const rows = [
    {
      label: "Image question",
      walks: [
        { name: "prefill image", nodes: [["vit_encoder", "enc"], ["LLM", "llm"]] },
        { name: "prefill text", nodes: [["LLM", "llm"]] },
        { name: "decode", nodes: [["LLM", "llm"]], loop: "until the end" },
      ],
      out: "text",
    },
    {
      label: "Image generation",
      walks: [
        { name: "prefill text", nodes: [["LLM", "llm"]] },
        { name: "denoise", nodes: [["LLM", "llm"]], loop: "once per step" },
        { name: "decode image", nodes: [["vae_decoder", "dec"]] },
      ],
      out: "image",
    },
  ];

  const Arrow = () => (
    <svg width="26" height="10" viewBox="0 0 26 10" aria-hidden="true" style={{ flex: "none", margin: "0 8px", display: "block" }}>
      <line x1="0" y1="5" x2="20" y2="5" stroke="var(--fig-wire)" strokeWidth="1.25" />
      <path d="M26 5 L19.5 1.75 L19.5 8.25 Z" fill="var(--fig-wire)" />
    </svg>
  );

  const Walk = ({ walk }) => (
    <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
      {walk.loop && (
        <div className="mfig-wire" style={{ position: "absolute", bottom: "calc(100% + 6px)", left: "50%", transform: "translateX(-50%)", fontSize: 12, whiteSpace: "nowrap" }}>
          loop {walk.loop}
        </div>
      )}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          padding: walk.loop ? 6 : "7px 0",
          border: walk.loop ? "1px dashed var(--fig-wire)" : "none",
          borderRadius: 8,
        }}
      >
        {walk.nodes.map(([name, role], i) => (
          <div key={name + i} style={{ display: "flex", alignItems: "center" }}>
            {i > 0 && <Arrow />}
            <span className="mfig-node" data-role={role}>{name}</span>
          </div>
        ))}
      </div>
      <div className="mfig-muted" style={{ position: "absolute", top: "calc(100% + 8px)", left: "50%", transform: "translateX(-50%)", fontSize: 12.5, whiteSpace: "nowrap" }}>
        {walk.name}
      </div>
    </div>
  );

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <div style={{ display: "flex", flexDirection: "column", gap: 8, width: "max-content", margin: "0 auto" }}>
          {rows.map((row) => (
            <div key={row.label}>
              <div style={{ fontWeight: 600, fontSize: 14 }}>{row.label}</div>
              <div style={{ display: "flex", alignItems: "center", padding: "26px 0 30px" }}>
                {row.walks.map((walk, i) => (
                  <div key={walk.name + i} style={{ display: "flex", alignItems: "center" }}>
                    {i > 0 && <Arrow />}
                    <Walk walk={walk} />
                  </div>
                ))}
                <Arrow />
                <span className="mfig-muted" style={{ fontSize: 13 }}>{row.out}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
