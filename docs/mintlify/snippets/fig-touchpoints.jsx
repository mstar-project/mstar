// The four places a model writes the state contract, for the state contract page:
//
//   <TouchpointsFigure caption="..." />
//
// Mintlify evaluates each snippet on its own, so the pieces sit inside the component.
// Styles are in style.css (.mfig).

export const TouchpointsFigure = ({ caption }) => {
  const cols = [
    ["Load", "once per process", "declare_state", "Checks the declarations, builds the resources and binds the handles."],
    ["Intake", "once per request", "state_layout", "Turns the layout into pages and refuses what can never fit."],
    ["Step", "once per batch", "declare_step", "Admits and plans the step, runs the forward and commits what it kept."],
    ["Forward", "in each layer", "add, read", "Runs the declared kernel on each row’s entries."],
  ];

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 12 }}>
          {cols.map(([name, when, call, engine]) => (
            <div key={name} style={{ display: "flex", flexDirection: "column" }}>
              <div style={{ fontWeight: 600, fontSize: 14 }}>{name}</div>
              <div className="mfig-muted" style={{ fontSize: 12.5, marginBottom: 10 }}>{when}</div>
              <span className="mfig-node" style={{ "--c": "var(--fig-wire)", "--t": "color-mix(in srgb, var(--fig-wire) 12%, transparent)", whiteSpace: "nowrap", padding: "6px 4px", fontSize: 12 }}>
                {call}
              </span>
              <svg width="10" height="26" viewBox="0 0 10 26" aria-hidden="true" style={{ display: "block", margin: "6px auto" }}>
                <line x1="5" y1="0" x2="5" y2="20" stroke="var(--fig-muted)" strokeWidth="1.25" />
                <path d="M5 26 L1.75 19.5 L8.25 19.5 Z" fill="var(--fig-muted)" />
              </svg>
              <div className="mfig-muted" style={{ flex: 1, padding: "9px 10px", border: "1px solid var(--fig-rule)", borderRadius: 6, fontSize: 12.5, lineHeight: 1.45 }}>
                {engine}
              </div>
            </div>
          ))}
        </div>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
