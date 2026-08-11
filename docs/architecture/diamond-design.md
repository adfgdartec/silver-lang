# Silver Diamond Design

Silver exists for people building AI systems that need to be understood, not
just executed.

## System Shape

```text
source.sv
  -> handwritten lexer
  -> recursive-descent parser
  -> AST
  -> explicit IR
  -> optimizer
  -> bytecode
  -> deterministic VM
  -> trace log
  -> agent/model/deployment evidence
```

## Diamond Principles

1. AI systems are graphs, so Silver stores computation as visible graph events.
2. Agents are deterministic workflows by default, not opaque loops.
3. Models can be trained elsewhere later, but the reference path must be
   inspectable from scratch.
4. Native Python modules share trace contracts instead of hiding
   implementation details behind external runtimes.
5. Every optimization must preserve observable traces or explain why not.

## Non-Goals For The Initial Rewrite

- No dependency on LLVM, parser generators, PyTorch, TensorFlow, or NumPy.
- No claim that the tiny GPT reference model is competitive.
- No hidden tool execution or nondeterministic agent behavior by default.
