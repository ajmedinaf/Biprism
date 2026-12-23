# Freeze audit

Written on 2026-12-23, with PRE-REL-002 added on the same day after its run. A preregistration is worth as much as the proof that it came first. Commit dates are set by the machine that commits, so they prove little to a third party. GitHub records when each push arrives. This page uses those times, copied to [`github-push-log.json`](github-push-log.json) from the repository's activity log.

**Grades.** *Server*: GitHub received the protocol before it received the result. *Local*: only the order of local commits and tags supports the freeze. *Not shown*: protocol and result first appear together.

Even a *server* grade does not prove that a run had not started before the push. Where the run time is recorded, it fits in the gap. All times are UTC.

| Study | Protocol reached GitHub | Result reached GitHub | Grade |
| --- | --- | --- | --- |
| PRE-H1-002, PRE-H1-003 and the first NQ-Open study | 2026-12-02 22:15 | Same push | **Local**: tags `h1-freeze-1` to `h1-freeze-3`. For NQ-Open, freeze commit `d5a7770` is dated three hours before the result commit `3a63381` |
| PRE-CAUSAL-001 | 2026-12-02 22:30, last version 2026-12-03 00:29 | Summary 2026-12-03 16:34, files later | **Server** for the protocol and the configuration, which are unchanged since. The planned tag `causal-freeze-1` was never published |
| PRE-GEN-001 | 2026-12-03 21:07 | 2026-12-12 01:09 | **Server** for the protocol text. The manifest, with the fitted predictors and the draw, is *local* (tag `gen-freeze-1`, 2026-12-03 21:25) |
| PRE-MIS-001, PRE-MIS-002 | 2026-12-12 01:09 | Same push | **Local**: tag `mis-freeze-1` is 18 minutes before the PRE-MIS-002 result commit |
| PRE-MIS-004, calibration and Stage 1 | 2026-12-12 01:09 to 01:22 | Same push or earlier | **Not shown** |
| PRE-MIS-005 | 2026-12-22 17:00 | 2026-12-22 18:49 | **Server**. Run time 70 minutes |
| PRE-MIS-006 | 2026-12-22 17:21, amendment 17:41 | 2026-12-22 23:18 | **Server**. Run time 3 h 22 min |
| PRE-RAG-001 | 2026-12-23 02:06 | 2026-12-23 03:32 | **Server**. The total run time is not recorded here |
| PRE-MIS-007 | 2026-12-23 08:57 | 2026-12-23 10:35 | **Server**. The questions were drawn after the push |
| PRE-REL-002 | 2026-12-23 17:00:35 | 2026-12-23 21:21 | **Server**. The questions were drawn 5 seconds after the push. Generation time 4 h 11 min. A fix of the file reader was pushed at 21:13, before any score |

## What follows

- The main results of Lines 1 and 3 and the retrieval study rest on *server* evidence. `L1-GAIN` and `L1-SAMPLING` do not depend on the first NQ-Open study.
- The Line 2 Stage 1 result keeps its verdict under its rule, but a reader has only the owner's word that the rule came first.
- Tags were published later than their commits, so a tag alone is not evidence of a date.
- For new studies, push the protocol and the manifest before the draw. The [protocol template](../protocol-template.md) makes this a gate.
