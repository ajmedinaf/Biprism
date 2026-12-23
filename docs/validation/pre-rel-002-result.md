# PRE-REL-002: result

**Status: the run is complete and the analysis has not produced a result yet.** This first version records a deviation before any score was computed.

## Deviations

1. **File reader, 2026-12-23.** The frozen analysis command stopped with a decoding error while it read shard 5, before it computed anything. One sampled answer holds the control character U+0085, and the frozen reader treats it as a line break. All 4,320 records are intact. `biprism.rel2_analysis_run` splits at line feeds only, checks every shard against the hashes written at generation, and then calls the frozen analysis unchanged. No frozen file was edited.
