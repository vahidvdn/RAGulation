# LLM-generated Gold set with automatic checks

The Gold set is drafted by an LLM and committed without human review, so Phase 2 isn't blocked on writing and checking 50 legal questions by hand. To keep it trustworthy anyway: each Gold question is grown from seed Units picked from the Corpus with a fixed seed (Cross-reference chains for Multi-hop and Cross-regulation questions), so its Expected Units come from the Corpus rather than the model's memory; every question must pass automatic checks (Expected Units exist and cover the seeds, no near-duplicates, a second model call confirms the seeds answer it, or for Unanswerable questions that the closest Units don't); and the drafting model is the stronger chat model, never the Judge's model, so the Judge doesn't grade its own questions.

## Consequences

- Each Gold question records `origin` and `reviewed`. Human review can be added later without changing the file format, and scores can then be reported on reviewed questions only.
- Gold set quality limits every benchmark result. A surprising score should first prompt a look at the Gold question, not the pipeline.
- Every Expected Unit and seed Unit is stored with a fingerprint of its normalized full text (the Unit and all its children). Today `eval generate` refuses to overwrite an existing Gold set without `--force`. Later, the fingerprints let a corpus change repair only the Gold questions it actually broke, instead of regenerating them all.
