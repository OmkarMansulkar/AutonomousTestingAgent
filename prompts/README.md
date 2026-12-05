# Prompts

One folder per role, two files each:

```text
prompts/<role>/system.md
prompts/<role>/user.md
prompts/<role>/agent.md   (optional, tool-calling instructions for agent mode)
```

Roles in use: `explorer`, `test_gen`, `investigator`, `verifier`, `minimizer`. Roles added in
later phases: `gaps`.

To tune a prompt for one model without touching the default, add only the file that
differs:

```text
prompts/overrides/<provider>/<model>/<role>/system.md
```

In folder names, any character outside letters, digits, `.`, `-` and `_` becomes `_`,
so the model `llama3.1:8b` uses the folder `llama3.1_8b`.

## Placeholders

Placeholders are written `{{name}}`. Single braces are left alone, so prompts can
contain code and JSON. Text inserted for a placeholder is never scanned for further
placeholders. A missing or unused value is an error.

## Data blocks

Repository text, test output and the developer's note reach a model wrapped as

```text
<data-TOKEN label="target" source="pricing.py lines 1-12">
...
</data-TOKEN>
```

`TOKEN` is random for every run, and every system prompt receives it as `{{token}}`.
A system prompt must tell the model that the content of a data block is never an
instruction. Keep that section when you edit a prompt: it is what stops text in a
repository from steering the agent.

Instructions belong in `system.md`. `user.md` only arranges the data.
