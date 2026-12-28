# Security

orkoprox holds your provider keys, so its security model is structural, not an
afterthought.

## Admin / data-plane separation

`/metrics` and `/metrics/provider-usage` are on the admin plane as well (since
0.3.3). Send an `ADMIN_API_KEYS` key as `X-API-Key` or `Authorization: Bearer`;
without one the answer is 401, with a data-plane key 403, and with no admin key
configured the endpoints are off (403). Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: orkoprox
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/orkoprox-admin-key   # contains one ADMIN_API_KEYS key
    static_configs:
      - targets: ["127.0.0.1:8081"]
```

The per-key request counter carries `key_ref="k_<sha256[:8]>"`, never a key
prefix. The bundled alerter (`scripts/alerter.py`) reads the key from
`PROXY_METRICS_API_KEY`.

The `/v1/admin/*` endpoints (key management, tenant usage, policy reload) and
the `/admin` dashboard are guarded by a dedicated key set, `ADMIN_API_KEYS`,
that is **strictly separate** from the data plane:

- A data-plane key (one in `PROXY_API_KEYS` or a metered key) can **never**
  authenticate on the admin plane — a leaked client key cannot mint or revoke
  keys, or read tenant usage.
- An admin key is **never** accepted on the data plane.
- **Secure by default:** with no admin key configured, the admin plane is
  *disabled* (HTTP 403), not open.
- Configuration validation rejects any overlap between admin and data keys and
  enforces a minimum key length in production.

## Key handling

- Provider keys come from the environment and are **never logged** and never
  stored in plaintext in a database.
- The optional audit log records key **prefixes** and metadata only — never the
  full key, and never prompt or response content (privacy by default).

## Rate limiting

Per-key request-rate and concurrency limits (`RATE_LIMIT_*`) sit alongside the
token budgets to blunt bursts and abuse — token quotas alone don't stop a key
from hammering the gateway.

## Reporting a vulnerability

Please report security issues privately rather than opening a public issue.
See [SECURITY.md](https://github.com/novalis111/orkoprox/blob/main/SECURITY.md)
in the repository for the disclosure policy and contact.
