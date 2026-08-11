# Silver Agent Contracts

Silver agents are replayable graph nodes in the native Python runtime.

Each agent has a name, bounded execution loop, ordered tool registry, workspace
memory, messages, append-only trace events, and replay digests.

```js
import { Agent, AgentWorkflow } from "silver-lang/platform";

const researcher = new Agent(
  "researcher",
  async (value, context) => context.tool("memory.lookup", value),
  { "memory.lookup": async (value) => ({ value, source: "workspace" }) },
);

const workflow = new AgentWorkflow();
workflow.add(researcher);
const result = await workflow.run("protein");
console.log(result.replay(), result.verifyReplay());
```

Each step records the selected tool, inputs, outputs, workspace writes, message
traffic, and stable payload digests. This makes workflows inspectable and
repeatable without hiding execution behind a framework.
