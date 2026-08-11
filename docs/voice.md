# Project Voice

Silver should sound like it was built by someone who cares about the machine and
the person trying to understand it.

## Write Like This

- Be direct.
- Show the execution path.
- Name what is real today.
- Name what is a contract for later.
- Prefer examples over slogans.
- Prefer small sharp APIs over clever abstractions.

## Do Not Write Like This

- Do not bury the actual behavior behind hype.
- Do not say "AI-native" without showing the trace, graph, or code path.
- Do not call something deterministic unless replay proves it.
- Do not call something visual unless it helps someone debug or learn.
- Do not add a framework-shaped wrapper around three lines of honest code.

## Coding Taste

Silver code should feel boring in the best way:

- dataclasses for visible data;
- plain functions for pipeline stages;
- explicit dictionaries for exported artifacts;
- no dependency unless the project becomes weaker without it;
- tests that read like promises;
- docs that tell the truth before they sell the dream.

## The Bar

If a student cannot trace it, it is not simple enough.

If a senior engineer cannot trust it, it is not rigorous enough.

That tension is the point of Silver.
