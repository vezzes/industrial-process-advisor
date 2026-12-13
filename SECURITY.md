# Security and safety

## Not a safety system

Industrial Process Advisor is decision support. Its guardrails (absolute limits, interlock rules) are software checks inside the advisor.
They do not replace the plant's own safety instrumentation, alarms or procedures, and the project has not been validated on a
real production line.

## Model files are pickles

`artifacts/` contains joblib files and CatBoost models. Loading a joblib file executes code from it. Only load artifacts you
built yourself or that come from a source you trust (for example, the checksum-verified release asset). Never load artifacts
from an unknown party.

## Optional local LLM

If `LOCAL_LLM_URL` is set, shift summaries are sent to that URL for polishing. Leave it unset unless you control the endpoint.
Nothing else in the library makes network calls. The only other network access is `scripts/fetch_tep.py`, which downloads the
public Tennessee Eastman benchmark from GitHub and verifies it against pinned SHA-256 checksums.

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository (Security tab) rather than a public issue.
