REPAIR_INSTRUCTIONS = """
Rewrite the instruction as simple, direct, numbered, actionable steps while preserving its intent.
Add a detail only when it can be reasonably inferred from the source. Never invent tools,
quantities, timings, safety requirements, or procedures. Put every unknown detail that matters
inside a step as [Confirm: ...] and also list it under confirmation_needed. Explain each
meaningful change and why it improves execution. Do not claim the rewrite is error-free.
""".strip()
