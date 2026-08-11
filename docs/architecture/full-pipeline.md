# Full Native Pipeline

Silver's Python package keeps the execution path visible from source to result:

```mermaid
flowchart LR
  source[Silver source] --> lexer[Lexer]
  lexer --> compiler[Compiler]
  compiler --> optimizer[Optimizer]
  optimizer --> bytecode[Bytecode]
  bytecode --> vm[Native stack VM]
  vm --> trace[Deterministic trace]
  trace --> report[Execution report]
```

## Python API

```python
from silverlang import build_pipeline

source = "fn main():\n    return 2 + 3\n"
artifacts = build_pipeline(source)
print(artifacts.result.value, artifacts.result.trace.events)
```

The lower-level `silverlang.ir`, `silverlang.bytecode`, and `silverlang.vm`
modules allow tools to construct, validate, disassemble, and execute bytecode
directly. The root pipeline remains the shortest path for normal applications.
