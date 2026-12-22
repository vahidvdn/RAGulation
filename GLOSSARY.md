# RAGulation

The shared language for the regulation corpus that every RAG pipeline reads from.

## Corpus

**Regulation**:
One EU legal act in the corpus: the AI Act (`AIA`, Reg. 2024/1689) or the GDPR (`GDPR`, Reg. 2016/679).
_Avoid_: law, document, source

**Corpus**:
Every Unit of every Regulation, plus the Cross-references between them, taken from the text as first published in the Official Journal.
_Avoid_: dataset, knowledge base

**Manifest**:
The record of exactly which source text the Corpus was built from: where it came from, when, and its fingerprint.
_Avoid_: lockfile, metadata

## Units

**Unit**:
Any addressable piece of a Regulation: a Chapter, Section, Article, Paragraph, Point, Recital or Annex. Units form a tree.
_Avoid_: chunk, node, element, provision

**Unit ID**:
The stable name of a Unit, such as `AIA.Art5.1.f` or `GDPR.Art4.1`. Citations always use Unit IDs.
_Avoid_: key, reference, path

**Chapter**:
A top-level grouping of Articles, numbered with Roman numerals.

**Section**:
A grouping of Articles inside some Chapters, in both Regulations.

**Article**:
The main binding building block of a Regulation, with a number and a heading.

**Paragraph**:
A numbered subdivision of an Article, written "Article 6(2)" in the legal text.
_Avoid_: clause, subsection

**Point**:
A lettered or numbered item listed inside a Paragraph or Article, written "Article 5(1)(a)" in the legal text.
_Avoid_: item, bullet, sub-paragraph

**Definition**:
A Point that defines a term for the whole Regulation, such as "'AI system' means …" in AIA Article 3.
_Avoid_: glossary entry

**Annex**:
A numbered appendix to a Regulation, such as AIA Annex III (high-risk use cases). Annexes are binding.
_Avoid_: appendix, schedule

**Recital**:
A numbered "whereas" statement before the Articles that explains intent. Recitals are non-binding.
_Avoid_: preamble, whereas clause

## Links between Units

**Cross-reference**:
A place where the text of one Unit names another Unit, such as "Article 6(2)" or "Annex III".
_Avoid_: link, citation, mention

**External reference**:
A Cross-reference to a legal act outside the Corpus, such as Directive (EU) 2016/680.
_Avoid_: outbound link

## Evaluation

**Gold set**:
The fixed list of Gold questions that every pipeline is measured against.
_Avoid_: test set, benchmark, dataset

**Gold question**:
One question in the Gold set, with its Question category, a reference answer and its Expected Units.
_Avoid_: test case, sample, query

**Question category**:
The kind of reasoning a Gold question needs: Lookup, Multi-hop, Cross-regulation or Unanswerable.
_Avoid_: type, difficulty

**Lookup**:
A Gold question answered by a single Unit, such as a Definition.

**Multi-hop**:
A Gold question whose answer needs several Units of one Regulation, usually joined by Cross-references.

**Cross-regulation**:
A Gold question whose answer needs Units from both Regulations.

**Unanswerable**:
A Gold question the Corpus does not answer. The right response is an Abstention.

**Expected Units**:
The Units a correct answer must cite, named by Unit ID at the most precise level that answers the question. Empty for an Unanswerable question.
_Avoid_: expected articles, gold citations, ground truth

**Citation hit**:
A cited Unit that is an Expected Unit or lies inside one. Citing a broader Unit than expected is not a hit.

**Article-level score**:
A citation score where every Unit ID is first raised to its Article, Recital or Annex. Used to compare pipelines that retrieve at different levels of detail.
_Avoid_: lenient score

**Strict score**:
A citation score that compares Unit IDs at the level written, using Citation hits.

**Abstention**:
A pipeline declining to answer because the Corpus does not support an answer.
_Avoid_: refusal, fallback

**Judge**:
The model that grades an answer's Faithfulness and correctness. It is never the pipeline being graded.
_Avoid_: grader, evaluator

**Faithfulness**:
How far every claim in an answer is supported by the text of the Units it cites.
_Avoid_: groundedness

**Run**:
One pass of one pipeline over the whole Gold set, producing a score per Gold question and a summary.
_Avoid_: experiment, eval
