# License

**Status** · Apache License 2.0 adopted on 2026-12-01 for the original Biprism software, by decision of the maintainer. The full text is in [`LICENSE`](../LICENSE) and the SPDX identifier `Apache-2.0` is declared in `pyproject.toml` and `CITATION.cff`.

## Rationale

MIT and Apache 2.0 were both considered. Both are permissive.

| Candidate | Redistribution requirements | Patent terms |
| --- | --- | --- |
| [MIT](https://opensource.org/license/mit) | Retain the copyright and permission notice in copies or substantial portions of the software. | Contains no explicit patent grant. |
| [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | Include the license, retain applicable notices, mark modified files, and reproduce applicable `NOTICE` attributions when a `NOTICE` file is supplied. | Includes an express contributor patent grant and terminates the grant for the work if the recipient brings certain patent litigation. |

Apache 2.0 was chosen for its express patent grant, which is common for research software that others may reuse.

## Scope and open points

- The license covers the original code, tests and documentation in this repository. Third-party models, datasets and publications keep their own terms. Model weights are not distributed here.
- `fixtures/pre-rag-001/boe/` holds short excerpts of consolidated laws. Fuente de los datos: Agencia Estatal Boletín Oficial del Estado. The consolidated texts are informative only.
- `fixtures/pre-rag-001/debian-handbook/` holds excerpts and questions derived from *The Debian Administrator's Handbook* and is distributed under **CC BY-SA 3.0**, not Apache-2.0. Each folder has a README with its terms.
- The two full corpora of PRE-RAG-001 are not distributed. `biprism.rag.corpus` downloads them from their public sources.
- PRE-REL-002 uses TriviaQA, whose licence is not clear. The repository holds its question identifiers and our scores, and no question, answer or alias text.
- Not yet verified: whether any thesis or institutional (UAX) terms affect the rights holder or the choice of license. Confirm this with the tutor before relying on the license for redistribution.
- The `LICENSE` text is the unmodified official Apache 2.0 text, including its generic appendix. No `NOTICE` file exists.

[GitHub guidance on repository licensing](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
