# Tiny GPT Reference Model

Silver's tensor and classifier APIs are deterministic educational primitives.
They are not a production LLM, but they provide inspectable model artifacts
with visible graph and training data.

```js
import { DenseLayer, MlpClassifier, Tensor } from "silver-lang/ml";

const model = new MlpClassifier([
  new DenseLayer(4, 8, "RELU"),
  new DenseLayer(8, 3, "LINEAR"),
]);
const tensor = Tensor.vectorGrad(1, -2, 3).relu().sum();
tensor.backward();

console.log(model.parameterCount(), tensor.inspect());
```

The model is deliberately simple so contributors can inspect every step before
Silver grows toward faster native kernels.
