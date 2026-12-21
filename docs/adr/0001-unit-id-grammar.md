# Unit ID grammar

Every Unit in the Corpus has a stable, human-readable Unit ID built from dot-separated segments that mirror the numbering printed in the legal text. Citations, Cross-references and the eval set all use these IDs, so changing the grammar later means rewriting every eval question. We chose readable IDs over opaque ones (hashes, EUR-Lex element ids) so a person can check a citation by eye, and we go down to Point level because many key rules (AIA Art. 5(1)(a)–(h), GDPR Art. 6(1)(a)–(f)) only exist as Points.

## The grammar

| Unit | Pattern | Example | Legal text |
|---|---|---|---|
| Regulation | `{REG}` | `AIA`, `GDPR` | Reg. 2024/1689, Reg. 2016/679 |
| Chapter | `{REG}.Ch{roman}` | `AIA.ChIII` | Chapter III |
| Section | `{REG}.Ch{roman}.Sec{n}` | `AIA.ChIII.Sec2` | Chapter III, Section 2 |
| Article | `{REG}.Art{n}` | `AIA.Art5` | Article 5 |
| Paragraph | `{REG}.Art{n}.{n}` | `AIA.Art6.2` | Article 6(2) |
| Point | `….{letter or n}` | `AIA.Art5.1.f` | Article 5(1)(f) |
| Sub-point | `….{roman, lowercase}` | `AIA.Art5.1.h.i` | Article 5(1)(h)(i) |
| Recital | `{REG}.Rec{n}` | `AIA.Rec27` | Recital (27) |
| Annex | `{REG}.Annex{roman}` | `AIA.AnnexIII` | Annex III |
| Annex section / point | `{REG}.Annex{roman}.Sec{X}` / `….{n}.{letter}` | `AIA.AnnexVIII.SecA`, `AIA.AnnexIII.1.a` | Annex VIII Section A, Annex III point 1(a) |
| External act | `EXT.{CELEX}` | `EXT.32016L0680` | Directive (EU) 2016/680 |

## Consequences

- **Unnumbered paragraphs get no segment.** When an Article's text is not split into numbered Paragraphs, its Points hang directly off the Article. So GDPR Article 4, point (1) is `GDPR.Art4.1`, not `GDPR.Art4.1.1`. Within one Article this is never ambiguous, because an Article either has numbered Paragraphs or it does not.
- **Subparagraphs are not Units.** "The second subparagraph of paragraph 1" resolves to the Paragraph (`….Art{n}.1`).
- Chapters and Sections are not themselves citation targets in answers, but they keep IDs so the graph can use them.
