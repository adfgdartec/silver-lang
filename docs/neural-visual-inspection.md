# The visual experiment report

Every `silver experiment` now leaves a complete visual explanation under its
output directory:

- `visual-report.html` — portable, standalone experiment dashboard;
- `visuals/feature-flow.svg` — source features, transformations, and tensor width;
- `visuals/network.svg` — observed shapes, parameters, activations, and gradients;
- `visuals/layer-health.svg` — per-layer signal health and findings;
- `visuals/training-health.svg` — real training/validation curves and diagnosis;
- `visuals/run-timeline.svg` — durable lifecycle events and metric history.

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
as unavailable, and feature transforms match the fitted Silver pipeline.
