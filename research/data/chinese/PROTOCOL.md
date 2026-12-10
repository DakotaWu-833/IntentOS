# Chinese permission pilot

The initial benchmark has 36 project-authored instructions, including 12 permissions, 12 prohibitions and 12 cases that require clarification. Each actionable label specifies the complete scope and target. Evaluate v0.8 first, freeze this split in Git, then train without these sentences. An exact or normalized duplicate with training invalidates the run. This set shares authorship with the development materials and cannot establish performance on real users.

Measure correct review proposals, wrong proposals, appropriate clarifications, missed actionable instructions, unexpected writes and scope leaks. Require confirmation for every Chinese proposal. Unsupported conditions, competing targets, quoted permission and reported speech should prompt clarification. Do not tune against the final results without recording that follow-up separately.
