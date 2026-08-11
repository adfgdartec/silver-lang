# Core ML Principles Side By Side

Silver should make the important ML structure native:

- data contracts;
- model graphs;
- training loops;
- evaluation evidence;
- agentic review workflows.

The point is not to make ML look magical. The point is to preserve the artifacts
a serious engineer needs to debug.

```js
import { compileSilverMl } from "silver-lang/ml";

const program = compileSilverMl(`
model classifier:
    features left, right
    labels low, high
    layer dense 4 relu
    layer dense 2 softmax
    dataset demo
    train epochs 10 learning_rate 0.1
`);
console.log(program.graph());
```

## Large Model Visualization

Large-model views are virtual. A 1 TB parameter-memory or one-trillion-parameter
profile is represented as metadata and rendered as a graph. Silver does not
allocate terabytes of tensors to prove the visualization works.

```js
const graph = program.graph();
console.log(graph.nodes, graph.edges, graph.parameterCount);
```

At fp16/bfloat16:

- 1 TB of parameter memory is about 500B parameters.
- 1T parameters require about 2 TB of parameter memory.
