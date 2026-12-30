# API Integration, Rate Limits, and Data Export Guide

## Purpose and Scope
This guide covers troubleshooting for REST API authentication errors, rate limits (HTTP 429), webhook delivery failures, and CSV/JSON data export timeouts.

## 1. API Authentication Errors (HTTP 401 and 403)
An HTTP `401 Unauthorized` response means the request is missing a valid Bearer token, the API key contains extra whitespace, or the key has been revoked or expired. Verify the request sends `Authorization: Bearer <API_KEY>` over HTTPS and confirm the key's status under Settings -> Developer -> API Keys. An HTTP `403 Forbidden` response means the key is valid, but lacks the required permission scope (for example, `reports:read` or `tickets:write`) or is blocked by an IP allowlist rule. Remind customers to rotate compromised keys immediately by creating a new key, updating their environment variables, and revoking the old key.

## 2. Rate Limits (HTTP 429) and Backoff Guidance
API rate limits protect platform stability and depend on the customer's SLA tier:
- Standard plan: 60 requests per minute
- Gold plan: 300 requests per minute
- Platinum plan: 1,000 requests per minute

When a client receives HTTP `429 Too Many Requests`, inspect the `Retry-After` response header (in seconds) and wait at least that duration before retrying. Recommend exponential backoff with random jitter, request batching where endpoints support bulk payloads, and caching rarely changing reference data instead of polling every second. Temporary rate-limit increases require approval from Solutions Engineering.

## 3. Webhook Delivery Failures
Webhooks require the receiving endpoint to return an HTTP `2xx` status code within 10 seconds. Timeouts, TLS certificate errors, or `5xx` responses trigger automatic retries with exponential backoff (1 minute, 5 minutes, 30 minutes, 2 hours, and 6 hours). After 5 consecutive failures, the webhook is paused and an alert email is sent to the workspace admin. To recover, inspect the recent delivery log under Settings -> Webhooks -> Delivery History, fix the destination endpoint or firewall rule, verify HMAC signature validation uses the raw request body, and click "Replay Failed Events" to re-deliver queued payloads.

## 4. Large CSV and JSON Data Export Timeouts
Synchronous browser exports time out after 60 seconds or when a query exceeds 100,000 rows. For large historical datasets, advise users to narrow the date range filter, select only required columns, or switch to **Asynchronous Export** mode. Async exports run in the background and email a signed download link that remains valid for 24 hours. For recurring bulk syncs, recommend paginated API calls using cursor pagination (`next_cursor`) with a page size of 500 to 1,000 records rather than deep offset queries.

## 5. Escalation Information Needed
Before escalating persistent API or export bugs to Engineering, gather the exact endpoint URL, HTTP method, response status code, UTC timestamp, `X-Request-Id` header value, and a sanitized sample request/response payload (with API keys and customer PII removed).
