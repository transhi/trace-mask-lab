# Answer labels and option order · follow-up design

[中文](CROSS.zh-CN.md) · [Results](README.md)

D13 showed 122/640 (4B) and 103/640 (8B) messages with the same wrong choice for all five instructions. The default scores alone differed by two cases. We are following up on D13, using the same data. This is a sensitivity check with paired controls, not independent replication.

Keep each request, instruction and option wording fixed. Score both frozen models and all five instructions on a complete 2 × 2 cross for all 640 cases. Group 0 replays the original. Group 1 replaces letters A…P by P…A while keeping rows in place. Group 2 reverses row order, carrying each original letter with its text. Group 3 reverses both, restoring ascending letters with reversed options. Undo letter remapping before comparing answers. This tests display sensitivity, including any effect of descending letter lists. It does not identify a particular circuit or isolate the meaning of a single token.

Primary question. Among the fixed D13 cases that gave a single wrong label five times, how many still give that same wrong label on all 15 changed prompts? How many become correct at least once? Report each group separately, how many are always right in the new presentation, transitions in both directions across all 3,200 predictions per group and any losses among originally all-correct cases. A single success among 15 attempts is diagnostic, not an automatic recovery strategy. Compare each change with group 0 replay and publish drift even if small. Flag claims resting on differences of the same scale as replay drift. Stop after this cross and a paired audit. Do not pick a best permutation for deployment on these data.
