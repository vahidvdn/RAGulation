# Citation scoring: Strict and Article-level

Gold questions name their Expected Units at the most precise level that answers them (often a Point, such as `AIA.Art5.1.f`), but pipelines retrieve at different levels of detail: one may cite `AIA.Art5.1.f`, another only `AIA.Art5`. We report two citation scores for every Run. The **Strict score** compares Unit IDs as written, and a cited Unit is a Citation hit if it is an Expected Unit or lies inside one (more precise is fine, broader is not). The **Article-level score** first raises every Unit ID to its Article, Recital or Annex and then compares. The Article-level score is the headline for comparing pipelines fairly; the Strict score shows which pipeline can find the exact provision.

## Considered options

- **Exact match only**: punishes a pipeline for citing a more precise Unit than the gold set, and gives no credit for the right Article.
- **Broader citations also count**: citing `AIA.Art5` for an Expected Unit `AIA.Art5.1.f` would reward vague citations, and citing a whole Regulation would always win.

## Consequences

Changing these rules changes every past Run's numbers, so Runs record the scoring version alongside the Gold set version.
