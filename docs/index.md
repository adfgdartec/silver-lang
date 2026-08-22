# Silver Documentation

Silver is an inspectable language runtime and machine-learning toolkit for
Python. The PyPI package is `silver-lang` and the command-line tool is `silver`.

Start with the [README](../README.md) for the project's purpose and a working
example, or follow the [Silver 1.0 quickstart](quickstart-1.0.md) to create a
complete local experiment. This index is organized by the question you are
trying to answer.

## Choose A Path

- **I want to use the package:** [Public API](api.md)
- **I want a complete first run:** [Silver 1.0 quickstart](quickstart-1.0.md)
- **I want to write Silver programs:** [Language syntax](language/syntax.md)
- **I want to understand compilation:** [Full compiler pipeline](architecture/full-pipeline.md)
- **I want to understand the design:** [Diamond design](architecture/diamond-design.md)
- **I want to build replayable workflows:** [Agent contracts](agents/contracts.md)
- **I want to learn the ML implementation:** [TinyGPT walkthrough](ml/tiny-gpt.md)
- **I want to inspect neural networks:** [Neural-network learning views](ml/neural-network-learning-views.md)
- **I want ML concepts compared plainly:** [Core ML principles side by side](ml/core-principles-side-by-side.md)
- **I want to test a release locally:** install the dev extra and run `python -m build`
- **I want to understand the package ecosystem:** [Silver ecosystem](ecosystem.md)
- **I want to split or publish the packages:** [Repository split guide](repository-split.md)
- **I do not know which package to install:** [Choose your Silver path](choose-your-path.md)
- **I want to contribute:** [Contributing guide](../CONTRIBUTING.md)

## Package Entry Points

```bash
silver run program.sv
python -m pytest
python -m build
```

```python
from silverlang import build_pipeline, run_source

source = "fn main():\n    return 2 + 3\n"
print(run_source(source).value)
print(build_pipeline(source).to_json())
```

## Project Shape

```text
silverlang/     Python language, compiler, runtime, VM, and ML source
packages/       Companion PyPI package source trees
docs/           language, architecture, agent, and ML documentation
tests/          Python core test suite
pyproject.toml  PyPI package metadata and scripts
```
