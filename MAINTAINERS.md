# Maintainer guide

This document contains repository-level release and packaging operations that
are intentionally separate from the user-facing README.

## Local checks

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m build
```

The six companion packages are maintained in their own repositories. Release
automation is tag-driven; inspect the repository workflow files before making
changes to publishing credentials or trusted publishers.
