# Neural Network Learning Views

Silver exposes inspected model runs at more than one level of detail.

## Full inspection

Use the full view when debugging the whole network. It shows every neuron, every
visible weight, activation values, gradients, classifier probabilities, and
layer statistics.

```js
import { Tensor } from "silver-lang/ml";

const output = Tensor.vectorGrad(1, -2, 3).relu().sum();
output.backward();
const inspection = output.inspect();
```

## Focused zoom

Use the focused view when teaching or zooming into one neuron. It keeps the
selected neuron's incoming and outgoing edges, hides unrelated edges, and dims
off-path neurons.

```js
const focused = output.inspect(1);
```

This means the same inspection data can be used in two modes:

- Full mode: understand the whole model graph.
- Focus mode: understand one neuron's local math without visual clutter.

## Code translation

Inspection data is ordinary JSON-compatible data, so applications can render
full or focused views in any frontend without a visualization-specific runtime.

The selected-neuron snippet expands the exact equation used in the visual:

```js
const z = bias + weight * inputFeature;
const activation = Math.max(0, z);
const gradient = dLossDz;
```

That is the learning contract: the graph, the math, and the code all point to
the same inspected execution.
