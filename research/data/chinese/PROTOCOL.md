# Chinese permission pilot

The initial benchmark has 36 project-authored instructions, including 12 permissions, 12 prohibitions and 12 cases that require clarification. Each actionable label specifies the complete scope and target. Evaluate v0.8 first, freeze this split in Git, then train without these sentences. An exact or normalized duplicate with training invalidates the run. This set shares authorship with the development materials and cannot establish performance on real users.

Measure correct review proposals, wrong proposals, appropriate clarifications, missed actionable instructions, unexpected writes and scope leaks. Require confirmation for every Chinese proposal. Unsupported conditions, competing targets, quoted permission and reported speech should prompt clarification. Do not tune against the final results without recording that follow-up separately.

## v0.9 follow-up

The 36 pilot cases now serve as known regressions. Reserve 18 development instructions and 48 new audit instructions before changing the parser or fitting the new model. The audit contains 24 actionable instructions and 24 clarification cases. Publish the old and new SDK outcomes with exact scope, target and polarity. Use only the development set and historical regressions when selecting the new weights. Exclude normalized matches to all three evaluation splits from the training corpus. Run the audit after freezing the candidate. Report the first result even if the candidate misses actionable instructions. All splits share project authorship.
