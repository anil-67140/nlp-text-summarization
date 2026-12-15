# Security policy

Report vulnerabilities privately via GitHub Security Advisories (Security tab → "Report a vulnerability"), not public issues.

## Design summary
- Uploads: magic-byte type detection, size/page limits, zip-bomb guard, sanitised file names, processed in memory.
- URLs: SSRF protection (public addresses only, redirect re-validation, size cap, robots.txt honoured). Residual DNS-rebinding
  window for HTTPS is documented in `src/textSummarizer/security/url_guard.py`; run the service in a network-restricted container for strict isolation.
- Prompt injection: document text is wrapped as untrusted data and flagged when it contains instruction-like patterns. This reduces,
  but cannot eliminate, the risk; do not give the summarizer tools or secrets beyond the text it summarizes.
- Privacy: external LLM providers are disabled by default and need server enablement plus per-request consent. Logs never contain document text.
- API: optional API keys (constant-time compare), per-key rate limiting, per-key job isolation, request size limits.
