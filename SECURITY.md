# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| Latest release on `main` | Yes |
| Older pre-releases | No, please upgrade |

## Reporting a vulnerability

Please **do not** open a public issue, discussion or pull request for a security
problem.

Report it privately through
[GitHub private vulnerability reporting](https://github.com/Official-Space-AI/OpenPhysGraspGen/security/advisories/new)
or by email to **official@spaceai.co.kr**.

Include:

- the affected version or commit,
- a description of the problem and its impact,
- steps or a minimal script to reproduce it.

## What happens next

| Step | Target |
|---|---|
| Acknowledge the report | 48 hours |
| Initial assessment and severity | 7 business days |
| Fix or mitigation plan shared with the reporter | 30 days |

We will credit reporters in the release notes unless they prefer to stay
anonymous. Fixes are released as a new version, and a GitHub security advisory is
published once a fix is available.

## Supply chain

Every release publishes an SBOM in SPDX and CycloneDX formats together with
SHA-256 checksums as release assets. Dependency changes in pull requests are
checked for known vulnerabilities and license policy. Vulnerabilities found in our
dependencies, and what was done about each, are recorded in
[docs/oss/vulnerability-log.md](docs/oss/vulnerability-log.md).

The container image is built from the released wheel on a pinned official Python
image, and its build provenance and SBOM are attested. A release stops on a known
vulnerability of severity high or above that has a fix. Findings without a fix are
mostly in the base image's Debian packages. The action on each is decided within a
time set by its CVSS score, as the
[response targets](docs/oss/vulnerability-log.md#response-targets) give: a day from
9.0, a week from 7.0, a month from 4.0 and three months below. Those scoring 7.0 or
above are also assessed one by one in a public issue before the first release that
ships them: a finding in code that the
image does not contain or never runs is recorded as not affected, with the reason,
and any other is accepted only until a stated date, when it is assessed again. The
quarterly `re-evaluation` issue reviews all of them again. The full Grype report is
attached to each release. The libraries that NumPy bundles in `numpy.libs` carry no
version in the image SBOM on purpose, and the zlib that PyArrow links into its own
libraries is in no SBOM, so automated matching skips both; their advisories are
checked by hand in the quarterly issue and whenever the image's NumPy or PyArrow
changes.
