# Silver Syntax

Silver starts with a small surface area.

```silver
agent researcher:
    goal "summarize a protein signal"
    tool "memory.lookup"

model tiny_gpt:
    vocab 256
    hidden 32
    layers 2

fn main():
    x = 2 + 3 * 4
    return x
```

Supported in the current executable subset:

- indentation blocks;
- integer, float, and string literals;
- arithmetic expressions;
- assignments;
- `return`;
- top-level `agent` declarations;
- top-level `model` declarations.

The language grows only when AST, IR, VM, and trace behavior are all specified.
