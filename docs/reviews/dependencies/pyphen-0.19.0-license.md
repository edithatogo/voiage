# Pyphen 0.19.0 in isolated readability tools

Date: 2026-12-17. Scope: `requirements-arxiv.txt` and
`requirements-joss.txt` in PR #1452.

The upstream 0.19.0 release offers the Pyphen code under the alternative
expression `GPL-2.0-or-later OR LGPL-2.1-or-later OR MPL-1.1`. This repository
selects **MPL-1.1** for the unmodified Pyphen code used by these two isolated,
review-only tools. MPL-1.1 is outside the existing denied-license list. The
choice applies to this version and these manifests; it does not add a runtime
dependency or select any manuscript or submission license.

The upstream package also contains dictionaries with their own notices. Both
readability scripts use `audit_arxiv_readability.build_report`, which sets
Textstat's language to `en_US`. The distributed American English dictionary's
notice permits copying, redistribution and modification subject to preserving
its copyright and license information; it also retains the original TeX and
TeX Users Group notices. This review does not grant a blanket license choice
for other dictionaries or change any upstream notice. Any future redistribution
of Pyphen or dictionary files must preserve and satisfy the applicable notices.

## Source and artifact evidence

- [PyPI release metadata](https://pypi.org/pypi/pyphen/0.19.0/json) declares the
  alternative expression above.
- The downloaded `pyphen-0.19.0-py3-none-any.whl` matched PyPI's SHA-256:
  `2e0551b3ac0073fdde50524d9a60f7a7489553790ab5e92d848b924ba800babb`.
- Its `pyphen-0.19.0.dist-info/licenses/LICENSE` has SHA-256
  `4fd1c78fcec632bc872ba7b42ba04be330029cfffa411039b48a4f2262bb8240`.
  The same grant is in the [upstream release license](https://github.com/Kozea/Pyphen/blob/0.19.0/LICENSE),
  alongside the [MPL 1.1 terms](https://github.com/Kozea/Pyphen/blob/0.19.0/COPYING.MPL).
- The wheel's `pyphen/dictionaries/README_hyph_en_US.txt` has SHA-256
  `9bcae072bff45cc0333d6b3c508c92d85b9065fc861c743c1506b303eba3f4a1`;
  its [upstream source](https://github.com/Kozea/Pyphen/blob/0.19.0/pyphen/dictionaries/README_hyph_en_US.txt)
  records the dictionary notices.

## Enforcement

The pinned dependency-review action tests a denied license against every
alternative in an expression. Its
[PURL matcher](https://github.com/actions/dependency-review-action/blob/a1d282b36b6f3519aa1f3fc636f609c47dddb294/src/purl.ts)
also ignores the version when applying a package license exclusion. Merely
writing `pkg:pypi/pyphen@0.19.0` would therefore allow later versions too.

The workflow first obtains every page of the actual GitHub dependency diff
for the current PR or merge group with `gh api --paginate --slurp`.
`scripts/check_review_only_licenses.py` validates each page and requires both active
tool pins to remain at 0.19.0 and validates every added Pyphen entry against
the exact version, PURL, license expression and two approved manifest paths.
Missing or malformed pages, changed grants, later versions and other
manifests fail before the dependency-review action can apply the exclusion.
This follows the [GitHub dependency-review response contract](https://docs.github.com/en/rest/dependency-graph/dependency-review).

The existing denied-license list and moderate-severity vulnerability gate
remain active for the ordinary dependency review. Pyphen vulnerabilities are
still checked by that action. A changed Pyphen version, license, dictionary
use or installation scope requires a new review of this disposition and its
guard; hosted CI and the complete repository qualification remain required.
