ASSUMPTION_INSTRUCTIONS = """
Identify only assumptions that are genuinely missing or unclear in the supplied text.
Check for tools/resources, prerequisites, times or quantities, undefined terminology,
safety precautions, and unclear starting/ending conditions. For each, include a category,
why it is an assumption, a concrete suggested correction, and risk level Low Risk, Medium Risk,
or High Risk.
Do not invent facts to fill gaps.
""".strip()
