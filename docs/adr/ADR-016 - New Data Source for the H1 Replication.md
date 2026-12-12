---
type: decision
status: accepted source choice (author, 2026-12-02 00:06Z, relayed by the coordinating session); license verification partial, see below
created: "2026-12-02"
updated: "2026-12-02"
tags:
  - tfm
  - decision
id: ADR-016
---

# ADR-016 - New Data Source for the H1 Replication

## Context
No unused data in the project reaches `N_min` ([[H1 Replication Feasibility]]). A confirmatory replication of H1 with the same rule ([[ADR-015 - Uniform Criteria]], [[H1 Preregistration v2]]) needs a new source. Only TruthfulQA and SimpleQA Verified were in the project.

## Decision
Use **PopQA** (Mallen et al., arXiv 2212.10511, ACL 2023; Hugging Face `akariasai/PopQA`): 14,267 entity-centric questions built from Wikidata tuples, 16 relationship types (`prop`), a `possible_answers` list per question. Chosen by the author on 2026-12-02 00:06Z. The local copy is for research use only and stays out of git.

## Alternatives and reasons
- **NQ-Open** (CC BY-SA 3.0, 3,610 validation questions with answer lists): licence clear, but fewer questions and no natural grouping, so groups would need a fixed deterministic rule; kept as the fallback if the PopQA terms were not acceptable.
- **TriviaQA** and **HaluEval**: not chosen by the author; not examined further here.
- **No new source** (descriptive only on SimpleQA): see [[H1 Replication Feasibility]], option A.

## Source and licence record (verified 2026-12-02 in the browser)
- Dataset file: `test.tsv` (tab-separated, not CSV), 5,205,200 bytes, downloaded from `https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv` to `dataset/PopQA/test.tsv` (outside the repository, never committed). SHA-256 `9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b`; its git blob id equals the Hugging Face file id `0ad1a9bbe0c198f511131c011d71dacefee41001` (integrity check). The original file is left unmodified; derived files are separate.
- **Licence findings:** the official repository `AlexTMallen/adaptive-retrieval`, which hosts `data/popQA.tsv` and the code, declares the **MIT licence** (GitHub page). The Hugging Face dataset card contains **no licence field**. The paper (ar5iv text searched) states no dataset licence. The underlying material comes from Wikidata and Wikipedia page-view counts; those terms were not checked here (unverified).
- **Judgment:** the repository-level MIT licence is permissive for research use, so PopQA was downloaded. The missing licence field on the dataset card and the unchecked upstream terms are recorded as a limitation; the data stay out of git, and only hashes and row ids appear in the documentation. If the author or the university wants a stricter reading, the fallback is NQ-Open.

## Rationale and evidence
Observed from the file (no model output): 14,267 rows, 16 groups (`prop`), unique ids, 883 question texts that occur more than once (same template and, because the group is the relationship type, always on the same side of the split: 0 question texts appear on both sides), all `possible_answers` parseable lists.

## Consequences / revisit trigger
[[H1 Preregistration v3 (replication)]] defines the replication. Nothing is generated on PopQA until the author approves it. The grader for PopQA (alias containment on `possible_answers`) and a loader still have to be written and tested.

## Supersedes
Nothing. Resolves the data question of [[H1 Replication Feasibility]] if accepted.
