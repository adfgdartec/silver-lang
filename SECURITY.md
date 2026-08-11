# Security Policy

Silver is alpha software. Do not run untrusted Silver programs or agent tools in
privileged environments.

## Supported Versions

| Version | Supported                 |
| ------- | ------------------------- |
| 0.1.x   | Security reports accepted |

## Reporting

Please report security issues through the repository issue tracker:

https://github.com/adfgdartec/silver.sv/issues

Include:

- affected commit or release;
- operating system and Python version;
- proof of concept or reproduction steps;
- expected and actual behavior;
- whether the issue can affect deterministic replay, trace integrity, package
  builds, or agent tool execution.

## Security Principles

- No hidden runtime execution.
- No network access in the reference compiler/runtime path.
- No parser generators or dynamic reflection dispatch in the language core.
- Agent tool calls must be explicit, bounded, logged, and replayable.
- Build outputs must be reproducible from source files.
