# Authoring a chapter

This file is the contract every chapter of the book satisfies. The tools
enforce most of it; the rest is judgement. The exemplar chapter
(`parts/ru/11-ch-02.html` and `parts/en/11-ch-02.html`) shows every element in
use.

## Sources of truth

- `data/spec.json` fixes, for every chapter: its id and file name, the layers it
  touches, the customer it works with, the number of diagrams, the ordered list
  of listing names, and the ids and titles of its sections. It also holds the
  requirements of the fictional customers.
- `data/terms.json` holds the vocabulary: the Russian form of every term, the
  variants it replaces, and the abbreviations with their expansions.
- `data/anchors.json` holds the external sources: address, date read, what the
  source says, the numbers the text may cite (`facts`), and the versions of the
  servers the book describes (`releases`).

When several authors work at once, only the editor changes these three files.
An author who needs a new term, source or section sends a proposal in a separate
file. Both locales of a chapter are written together and are isomorphic element
for element.

## The rhythm of a chapter

```
<section class="chapter" id="ch-N">
  .chead  (eyebrow, .strata with the chapter's layers, h2#s-N with <span class="num">N</span>)
  .goals  (4–5 outcomes)
  h3#s-N-1  The task: … (+ .rec badge linking the customer in Appendix G)
  h3 … sections            (dl.def definitions, figure.dia for the mechanism)
  .tabs                    (Naive / Considered / The difference around the central listing)
  .warn                    (common mistakes; Appendix D is built from them)
  h3#s-N-last data-level="3"  In depth: …   (h4 sub-sections, all data-level="3")
  .quiz data-level="2"     (exactly 3 <details>)
  .recap                   (takeaways + .seealso links)
</section>
```

Level 1 must read as a complete book on its own: nothing visible there may refer
to a hidden passage. Naive tabs, `.gloss`, `.note` and the quiz are level 2.
"In depth" is level 3 entirely.

## Numbers

Every number of time, speed or bandwidth stands in an element with `data-kind`
and `data-ref`, and the page shows the kind. The mark may be on the number
(`<data …>`), a table cell, a whole table (`.tw`) or a diagram (`.svg-wrap`).

| `data-kind` | `data-ref` | Where the number must be found |
|---|---|---|
| `measured` | `m1:key` | `results` of `data/measurements/m1.json`, recomputed from the raw runs |
| `cited` | id of a source | `facts` of that source in `data/anchors.json` |
| `computed` | name of a listing | the output of that listing; `ch-1/listing` names another chapter |
| `required` | `CF6` | `facts` of that customer in `data/spec.json` |

The output of a simulator is `computed`, and the text beside it states the
assumptions. A measurement on the laptop is never presented as a property of a
server accelerator. A measurement records the date, the model with its checksum,
the server version, the accelerator, the full configuration and the load
profile; its script is in `tools/measure/`.

## Listings

- Python 3.13 or later, self-contained, standard library, no network,
  deterministic. A listing ends with an `if __name__ == "__main__":` block that
  asserts what the text claims and prints the numbers the text quotes.
- Markup: `<figure class="code" data-fold="N"><figcaption><span class="file">stem.py</span></figcaption><pre><code>…</code></pre></figure>`.
  Escape `<`, `>` and `&`. `data-fold="0"` under 14 lines, otherwise the number
  of lines shown folded.
- Shell and YAML listings carry `data-run="no"`; the page then says that they are
  not run at build time. `check_configs.py` validates syntax and schema,
  `check_flags.py` compares every option and metric with the described version.
- Code is identical in both locales except comments, docstrings and string
  literals.
- Annotations: `<div class="gloss" data-level="2">` with rows
  `<div><span class="at" data-anchor="unique fragment">строка ?</span><p>…</p></div>`.
  `python3 tools/gloss_lines.py FILE…` fills in the line numbers.
- The first listing of a chapter is the naive solution.

## Diagrams

- Inline SVG: `<figure class="dia"><div class="svg-wrap"><svg viewBox="0 0 880 H" role="img" aria-label="one full sentence" xmlns="…">`,
  H between 230 and 420, no `width` or `height`.
- Colour only through `currentColor`, `var(--sA…--sG)`, `var(--muted)`,
  `var(--line)` and `var(--line-strong)`. A layer colour means its layer:

  | A | B | C | D | E | F | G |
  |---|---|---|---|---|---|---|
  | workload and service levels | model | model server and scheduler | KV cache and memory | accelerators and network | platform and operations | security, tenants, cost |

- Strokes: 1.3–1.4 connectors, 1.5–1.6 boxes, 1.8 boxes in a layer colour, never
  above 2. Solid fills only for small quantity marks at `opacity="0.85"`.
- One `<marker>` per diagram with a unique id (`ar2a`, `ar2b`, …).
- Labels: Inter 11–13px; secondary JetBrains Mono 10.5–11px in `var(--muted)`.
- Caption: `<figcaption><b>Диаграмма {{DIA}}.</b> …` or `<b>Diagram {{DIA}}.</b> …`.
  The build numbers the diagrams. The sentence states a conclusion.
- Stepped diagrams: `figure.dia[data-steps]` with
  `<g data-step="1" data-caption="…">` groups numbered from 1.
- The SVG of the two locales is identical except for `<text>`, `aria-label` and
  `data-caption`.

## Prose

The rules apply to every string a reader sees, including table cells, captions,
diagram labels and comments inside listings.

1. **Direct statements.** A sentence says how a thing works. "Not X but Y" is
   used only when the choice between X and Y is the content. No evaluative
   introductions, rhetorical questions or slogans.
2. **The first sentence of a paragraph is its claim.** A number is followed by
   what it implies.
3. **Complete sentences.** A noun keeps the words that identify it: "memory
   bandwidth", never a bare "bandwidth". Few colons and semicolons.
4. **Literal verbs.** No metaphors without an exact meaning.
5. **Dashes.** Russian uses a dash where its grammar requires one and never a pair
   of dashes around a parenthesis. English uses verbs instead of em dashes.
6. **Terms.** Russian uses the form given in `data/terms.json` with the English
   original in brackets at first mention. An abbreviation is expanded at its
   first mention in every chapter.
7. **The author is "we".** The text does not describe itself: no "this section
   shows".
8. **English is an independent text** in British spelling. It makes the same claims
   in the same paragraphs, but is not a word-for-word translation.
9. **A quotation from a foreign source** is given in the language of the locale;
   the original goes into a note.

`python3 tools/prose_report.py --list FILE…` lists candidate sentences for
review. It reports and does not decide.

Versions, options, server capabilities and accelerator characteristics are taken
from official documentation, source code or a paper, never from memory. The
source stands beside the claim as `<a class="src" data-source="id" …>`. Links to
the neighbouring books are used only where the reader needs them.

Customers are fictional (Appendix G). Phone numbers and e-mail addresses come
only from ranges reserved for examples.

## Checks

```sh
./check_all.sh                               # the whole book
./check_all.sh ch-N /tmp/ch-N.html /tmp/ch-N # one chapter, separate output
```

The second form lets several authors work at once. Before a chapter is accepted,
look at it in the browser in both locales and both themes, step through its
diagrams and read the console.

**A new check needs a bait**: a deliberate violation in `tests/` that must trip it.
A defect that was found gets a test that fails before the fix.

| Exit code | Check |
|---|---|
| 4 | `check_drift.py` |
| 5 | `check_isomorphism.py` |
| 6 | `dia_lint.py` |
| 8 | `style_lint.py` |
| 9 | `check_terms.py` |
| 10 | `check_contrast.py` |
| 11 | `check_fictional_data.py` |
| 12 | `check_configs.py` |
| 13 | `check_flags.py` |
| 14 | `check_numbers.py` |
| 15 | `check_calculator.py` |
| 16 | `gloss_lines.py --check` |
