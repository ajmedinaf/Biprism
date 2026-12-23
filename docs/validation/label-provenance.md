# Where every label comes from

Compiled on 2026-12-23 from the records of each study. It adds no label and changes no result. "Recorded as the author's" means that a repository record says so; nobody witnessed the labelling, and one person did it.

| Study | What decides correct or incorrect | Human labels | Use in the claims |
| --- | --- | --- | --- |
| Line 1 (three H1 studies, PRE-GEN-001) | A language model as judge: Phi-3.5-mini for Gemma (J1, primary), and the answering model itself (J0) | Audit sheets of about 40 rows, recorded as the author's. [NQ-Open](nqopen-judge-audit-dev.md), [PopQA](popqa-judge-audit-dev.md), [TruthfulQA](truthfulqa-grader-audit-v3.md): the TruthfulQA labels were transcribed from a message and the transcription was never confirmed | The verdicts rest on the judge. The human sheets only check it |
| PRE-CAUSAL-001 (Line 3) | Model judge | One sheet of 40 rows, recorded as the author's (agreement 0.947, kappa 0.865) | Validity gate only |
| PRE-MIS-001 | Model judge | 40 labels. They equal an earlier archived set in 40 of 40 cases and their origin could not be verified. **The gate report is void** ([ADR-021](<../adr/ADR-021 - Freeze Tag Recreation and PRE-MIS-001 Deviation Record.md>)) | None. The study was not evaluated |
| PRE-MIS-002, PRE-MIS-004, PRE-MIS-005, PRE-MIS-007 | A fixed rule: the parsed letter against the dataset key | None for the outcome. The parser check of Stage 0 used 150 labels recorded as the author's, but the file times leave about one minute for all of them. **This is an open point** | The parser check is not used as evidence |
| Line 2 pilot of 30 questions | Sheet recorded as labelled blind by the author | 60 responses | Descriptive only, no verdict |
| PRE-MIS-006 | Phi-3.5-mini (J1). Its gate was reused from PRE-GEN-001 | None in this run | Both verdicts rest on the judge |
| PRE-RAG-001 | An automatic process labelled the CAL, test and reserve answers blind. J1 labelled TRAIN. The questions were written by a language model (Claude) | **None. No person wrote, labelled or reviewed anything** | All of its results. A second language model agreed on 99 of 100 rows, which is not a human check |

NQ-Open gold answers come from the public dataset. They were not checked here, and some are outdated or incomplete (see the NQ-Open audit).
