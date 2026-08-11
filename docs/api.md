# Public API

Silver is distributed as the `silver-lang` Python package on PyPI. Its import
package is `silverlang`.

## Language Runtime

```python
from silverlang import Lexer, build_pipeline, run_source

source = "fn main():\n    return 2 + 3\n"
tokens = Lexer(source).lex()
artifacts = build_pipeline(source)
value = run_source(source)
```

The root API exposes tokenization, compilation, execution, deterministic traces,
source digests, and execution manifests.

## ML

```python
from silverlang.ml.tensor import Tensor

tensor = Tensor.vector_grad(1, -2, 3).relu().sum()
tensor.backward();
```

## Platform Modules

The package also exposes `silverlang.platform`, `silverlang.ir`,
`silverlang.pipeline`, and `silverlang.vm` for package management, graphs,
agents/workflows, compiler/bytecode inspection, and deterministic stack-machine
execution.

## Inspection and Model Families

```python
from silverlang import teach_network

study = teach_network()
print(study.summary)
```

The model-family blueprints are metadata and graph contracts, not claims that
the package allocates a trillion-parameter model in memory. They make the
attention pattern, component boundaries, estimated scale, and composition
choices inspectable before an execution backend is selected.

## CLI

```bash
silver run program.sv
```
