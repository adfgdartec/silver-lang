# The visual experiment report

Every `silver experiment` now leaves a complete visual explanation under its
output directory:

- `visual-report.html` — portable, standalone experiment dashboard;
- `visuals/feature-flow.svg` — source features, transformations, and tensor width;
- `visuals/network.svg` — observed shapes, parameters, activations, and gradients;
- `visuals/layer-health.svg` — per-layer signal health and findings;
- `visuals/training-health.svg` — real training/validation curves and diagnosis;
- `visuals/run-timeline.svg` — durable lifecycle events and metric history.
- `visuals/decision-guide.svg` — ranked interventions with evidence, expected
  effect, and verification criteria.

```bash
silver experiment silver-project.json
silver report .silver/experiment-report.json
```

The HTML embeds the generated SVGs, so it can be shared without a server or
JavaScript runtime. The consolidated JSON names each visual and contains the
underlying model, neural-input, diagnostic, training, and run data. Regenerating
with `silver report` validates that visual paths remain inside the report
directory.

These views are evidence-backed: unobserved activation or gradient values render
as unavailable, and feature transforms match the fitted Silver pipeline. Use
`silver decisions .silver/experiment-report.json` to print the same
machine-readable plan without opening the HTML report.

Use `silver validate .silver/experiment-report.json --strict` in CI or a model
registry gate. It checks both report schemas, every referenced SVG, and path
safety; strict mode rejects critical decision plans.

Use `silver compare BASELINE CANDIDATE` to decide whether a change improved the
system. The comparison reports health and loss deltas plus resolved and newly
introduced decision codes.
