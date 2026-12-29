<div align="center">

<img src="assets/logo.svg" width="140" alt="Serving Large Language Models">

# Serving Large Language Models

**A bilingual textbook in a single HTML file on running open-weights language
models on your own infrastructure. It covers accelerator memory, the choice
of accelerators and model servers, scheduling, quantisation, several accelerators and nodes, Kubernetes,
load testing, operations, multi-tenancy, security and the cost of a token.**

[![ci](https://github.com/laputski/book-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/laputski/book-serving/actions/workflows/ci.yml)
[![deploy](https://github.com/laputski/book-serving/actions/workflows/deploy.yml/badge.svg)](https://github.com/laputski/book-serving/actions/workflows/deploy.yml)
[![weekly](https://github.com/laputski/book-serving/actions/workflows/weekly.yml/badge.svg)](https://github.com/laputski/book-serving/actions/workflows/weekly.yml)
[![site](https://img.shields.io/badge/read-serving.ragworld.org-0072B2)](https://serving.ragworld.org)
[![python](https://img.shields.io/badge/python-3.13%20%7C%203.14%20%7C%203.15-3776AB?logo=python&logoColor=white)](https://serving.ragworld.org)
[![languages](https://img.shields.io/badge/languages-EN%20%7C%20RU-555)](https://serving.ragworld.org)
[![text](https://img.shields.io/badge/text%20%26%20diagrams-CC%20BY%204.0-97CA00)](LICENSE-CONTENT)
[![code](https://img.shields.io/badge/code-MIT-blue)](LICENSE)

**[Read it at serving.ragworld.org →](https://serving.ragworld.org)**

*Читайте документацию репозитория по-русски: [README.ru.md](README.ru.md)*

</div>

---

The book has an introduction, 17 chapters and 7 appendices, with 39 hand-drawn
SVG diagrams and 82 listings in each language. The reader is an engineer who is
responsible for a server of language models, writes Python with confidence, and knows Linux
and containers. No knowledge of GPU internals is assumed.

Python listings are checked by ruff and mypy and executed without a network or
a GPU. Server commands and Kubernetes manifests are validated for syntax and
schema and are marked as not run at build time. Appendix B is an accelerator memory
calculator for open-weights models.

Every performance number carries a visible label: **measured** (the
configuration, the script and the raw runs are in this repository), **cited**
(the source is named) or **computed** (a listing of the same chapter prints it).

The book is part of the [ragworld.org](https://ragworld.org) series, alongside
[Forward Deployed Engineering](https://github.com/laputski/book-fde) and
[Advanced Python for RAG](https://github.com/laputski/book-python).

## Repository layout

| Path | Purpose |
| --- | --- |
| `serving-advanced.html` | the assembled book; a build artefact kept in the repository |
| `parts/` | sources: the shell (`00-head`, `99-tail`), the core of the calculator, one file per chapter under `ru/` and `en/` |
| `build.sh` | assembles the book, numbers the diagrams, embeds the calculator data, the icons and the register of measurements |
| `check_all.sh` | every check in order |
| `examples/` | listings of both locales extracted from the book, the run manifest and what each listing printed |
| `check_examples.sh` | listing verification: parse, ruff, mypy, execution |
| `data/spec.json` | the source of truth for chapters, sections, listings, diagram counts and the requirements of the fictional customers |
| `data/terms.json` | the vocabulary of both locales and the known abbreviations |
| `data/anchors.json` | external sources with the dates they were read, the numbers the text may cite, and the server versions the book describes |
| `data/models.json` | shapes of the models offered by the calculator |
| `data/measurements/` | raw results and full configurations of the measurements |
| `data/flags/` | options and metrics of each model server at the described version |
| `schemas/` | JSON schemas for the manifests: Kubernetes, InferencePool, LeaderWorkerSet, KEDA |
| `tools/check_isomorphism.py` | both locales share one structure and match the spec |
| `tools/dia_lint.py` | the diagram rules: colours, strokes, captions, numbering, shared geometry |
| `tools/style_lint.py` | the dash rules of each language, British spelling, no hand-written diagram numbers |
| `tools/gloss_lines.py --check` | the line numbers in the notes under a listing point at the right lines |
| `tools/check_terms.py` | no replaced variant of a term; every abbreviation is expanded in its chapter |
| `tools/check_contrast.py` | diagram labels reach 4.5:1 and diagram lines 3:1 on every ground of every theme |
| `tools/check_fictional_data.py` | phone numbers and e-mail addresses come only from ranges reserved for fiction |
| `tools/check_configs.py` | YAML and shell listings: syntax and schema |
| `tools/check_flags.py` | every server option and metric exists in the described version |
| `tools/check_numbers.py` | every performance number has a kind and is found in its basis |
| `tools/check_calculator.py` | the calculator agrees with the listings of chapter 2 and with published values |
| `tools/check_drift.py` | staleness: age of the last source check, new releases, dead links |
| `tools/measure/` | the measurement scripts |
| `tools/snapshot_*.py` | refresh `data/flags/`, `data/models.json` and `schemas/`; run by hand, need the network |
| `tests/` | unit tests of the tools; every check has a bait, that is, a deliberate violation that must trip it |

## Working locally

```sh
python3 -m pip install -r requirements-check.txt   # the check of the calculator also needs Node
./build.sh            # reassemble the book after editing parts/
./check_all.sh        # run every check that needs no network
python3 tools/check_drift.py   # sources, releases, links
```

Preview: `python3 -m http.server 8733`, then open
`http://localhost:8733/serving-advanced.html`. The parameter `?lang=en` or
`?lang=ru` selects the language.

The rules for authors are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Self-updating

The rule: **data updates automatically, prose changes only through review.**

- `ci.yml` runs on every push. It checks that the build is reproducible and
  runs the whole chain of checks on Python 3.13, 3.14 and 3.15.
- `weekly.yml` runs on Mondays or on demand. It verifies that every source in
  `data/anchors.json` still answers, stamps the check date into Appendix E, and
  opens an issue labelled `drift` when a source is overdue for review, a server
  has a new release, or a link is dead. A person corrects the text.
- `deploy.yml` publishes the book on GitHub Pages after `ci.yml` succeeds on a push to `main`.

## Licensing

The code of the repository (build and check scripts, tools, the page script,
the extracted listings) is under the MIT licence, see `LICENSE`. The text and
the diagrams are under CC BY 4.0, see `LICENSE-CONTENT`. The schemas in
`schemas/` come from their projects; `schemas/index.json` names the origin of
each file.

*Comments inside the Russian listings are Russian by design. The English locale
carries the same listings with English comments, and the build verifies that the
code is otherwise identical.*
