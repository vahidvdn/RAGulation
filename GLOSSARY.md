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
