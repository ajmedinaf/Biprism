# Phase 2.3 generality: runbook for the 3B-4B candidates

Status: configs written; nothing downloaded and nothing run. A preregistered protocol must freeze the models, revisions, prompts and analysis before any run.

## Why 3B-4B

The owner's GPU has 16 GB of VRAM. A 7B-8B model in bf16 needs about 15 GB for the weights alone, before activations and the hook, so it does not fit.

## Models

- Primary: `Qwen/Qwen3-4B` (revision `1cfa9a72…`, Apache-2.0, about 8 GB in bf16). Set `enable_thinking=False` in the chat template, so each answer is one short line without a `<think>` block. Check the rendered prompt before a run.
- Second family: `meta-llama/Llama-3.2-3B-Instruct` (revision `0cb88a4f…`, Llama 3.2 Community License, gated). The owner accepts the licence on Hugging Face before downloading on the lab machine.
- Configs: `configs/stage2-generality/qwen3-4b.toml` and `llama-3.2-3b.toml`. Both set `downloaded = false` and `run = false`.

## What a run needs

1. The protocol, frozen with its manifest, which fixes the models, revisions, prompts, the layers to read and the analysis. The Gemma analysis (PRE-MIS-004 and 005) is not transferred automatically.
2. The same rows and item ids as the reference study, checked for disjointness.
3. The Line 1 analysis (`biprism` existing modules) on the new rows, with the same bootstrap.

## Limits

Two more models give two more units. They cannot say that the result holds for other models, sizes or families. A result that holds for one of them is a generality result for that model only.
