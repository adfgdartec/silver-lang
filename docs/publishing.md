# Publishing independent Silver repositories

The root checkout remains the umbrella repository. The standalone package
repositories are `silver-lang`, `silver-data`, `silver-diagnostics`,
`silver-run`, `silver-adapters`, and `silver-torch`.

## Local export

Commit the umbrella repository first, then run:

```bash
python scripts/export_repositories.py
```

This creates `../silver-repositories/`, exports the five companion packages
with `git subtree split`, creates the root `silver-lang` repository, and adds
CI and PyPI release workflows. It does not create GitHub repositories or push.

To choose another output directory:

```bash
python scripts/export_repositories.py --output ../my-silver-repositories
```

The destination must not already exist for any exported repository.
Use `--owner YOUR_GITHUB_USERNAME_OR_ORG` to rewrite each exported
`pyproject.toml` URL to your GitHub owner.

## GitHub terminal actions

```bash
gh auth login
OWNER=YOUR_GITHUB_USERNAME_OR_ORG
gh repo create "$OWNER/silver-data" --public --source="../silver-repositories/silver-data" --remote=origin --push
gh repo create "$OWNER/silver-diagnostics" --public --source="../silver-repositories/silver-diagnostics" --remote=origin --push
gh repo create "$OWNER/silver-run" --public --source="../silver-repositories/silver-run" --remote=origin --push
gh repo create "$OWNER/silver-adapters" --public --source="../silver-repositories/silver-adapters" --remote=origin --push
gh repo create "$OWNER/silver-torch" --public --source="../silver-repositories/silver-torch" --remote=origin --push
gh repo create "$OWNER/silver-lang" --public --source="../silver-repositories/silver-lang" --remote=origin --push
```

Use `--private` instead of `--public` when appropriate. If creating repos in
the GitHub web UI, leave each repository empty before pushing.

## GitHub web actions

For each repository, open `Settings -> Environments`, create an environment
named `pypi`, and optionally add required reviewers. Then configure the PyPI
project's Trusted Publisher with the exact GitHub owner, repository, workflow
`release.yml`, and environment `pypi`.

## Release actions

From each exported repository:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m build
git tag v0.1.0
git push origin main --tags
```

For `silver-torch`, install `.[dev,pytorch]` when running the PyTorch tests.
`silver-data[dev]` includes pandas because its test suite exercises DataFrame
conversion.
Rehearse on TestPyPI first. PyPI versions cannot be overwritten.

Trusted Publishing uses GitHub Actions OIDC and short-lived credentials. See
the [PyPI Trusted Publishing guide](https://docs.pypi.org/trusted-publishers/)
and [GitHub's local repository import guide](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).
