# JOSS working-draft PDF inspection

Observed on 16 November 2026 by Codex chat
`01a1e3d8-fb04-7010-a038-2a5478662a5d`. This is a bounded automated visual
inspection, not human author approval, scientific review or JOSS acceptance.

## Render and identity

- Draft PR head: `d36c33f6b4fb480828ddb9aae0121f3379667015`; the draft itself
  is bound to software revision `57d2916586d107c8affe90355e453abe27f01c26`.
- Inara commit `88ee5d656f147d801448ce77ad8375619d383df6`, Pandoc 3.6.4,
  GNU Make 3.81, latexmk 4.87, LuaHBTeX 1.24.0 / TeX Live 2026 and the isolated
  official Hack 3.003 font were used. The Pandoc and Hack archives were fetched
  from their respective official GitHub releases; their locally observed SHA-256
  values were `88af17f1885afacb25f70ce4c8c44428feb6da860b6cf690e30da77998456c7f`
  and `0c2604631b1f055041c68a0e09ae4801acab6c5072ba2db6a822f53c3f8290ac`.
  No independent publisher checksum was supplied by those release API records.
- The PDF has four A4 pages and SHA-256
  `f2a8373013c57bd3bae22a94c7e1382e162caa86ad494021b5c6f7902322738e`.
  [Attempt 5](attempt-5/receipt.json) records the exact inputs, tool paths,
  commands, source-integrity and render-stage results. The renderer's own
  immutable receipt correctly retains `visual_review: not_performed`; this
  separate inspection was performed after that receipt was written.
- `qpdf --check` reported no syntax or stream-encoding errors; this is not a
  comprehensive PDF conformance check. `pdffonts` reported the five fonts as
  embedded. `pdftotext -layout` extracted the notice, sections and references;
  the text extraction is not a substitute for visual inspection.

## Page-by-page observations

All four pages were rendered at 105 dpi with `pdftoppm` and inspected. No obvious
clipped body text, overlap or unreadable citation was seen at that resolution.
The visible DRAFT watermark and explicit working-draft notice are retained.

1. The title, provisional author and affiliation, draft notice, Summary and
   Statement of need are readable. The JOSS template sidebar contains default
   editor/reviewer labels, `01 January 1970` and a placeholder draft DOI.
2. State of the field and Software design are readable; citations appear.
3. Research impact, AI disclosure, Acknowledgements and four references are
   readable. The disclosure and acknowledgements explicitly remain incomplete.
4. The fifth reference occupies the top of an otherwise mostly empty page. This
   orphaned final-reference page is a layout issue to recheck on the actual
   final edition; do not remove the reference or alter the unmodified JOSS
   template merely to force a pass.

The placeholder DOI, date, editor/reviewer metadata and footer are renderer
defaults, not journal records. The draft is not suitable for submission or
delivery as an approved paper. The manuscript owner should address the page-4
layout after the accepted content is settled, then render and inspect the exact
final edition again.

## Retained failed attempts

- [Attempt 1](attempt-1/receipt.json) reached the PDF stage but encountered
  local storage exhaustion during temporary-file creation. Its recorded `/tmp`
  paths reflect the original location before this lane moved its scratch tree.
- [Attempts 2](attempt-2/receipt.json) and [3](attempt-3/receipt.json) failed
  because LuaTeX did not find a writable absolute cache under its default
  output-path restrictions. No global TeX policy was changed.
- [Attempt 4](attempt-4/receipt.json) used a process-local relative cache and
  progressed to the missing Hack font. The font was subsequently installed
  only in this lane's scratch directory.
- [Attempt 5](attempt-5/receipt.json) used the isolated font and cache and
  completed. Each adjacent `render.log.gz` decompresses byte-for-byte to the
  log named by that attempt's original receipt.

The final PDF remains local at
`/Volumes/PortableSSD/innovate-joss-pdf.vcCA7r/work/attempt-5/paper.pdf`.
It was not submitted or published.
