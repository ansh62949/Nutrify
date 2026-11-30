# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| 2.x (Nutrify) | :white_check_mark: |
| < 2.0 (Legacy) | :x: |

---

## Reporting a Vulnerability

If you discover a security vulnerability in Nutrify, please report it responsibly. Do NOT create public GitHub issues for security vulnerabilities.

Please report findings with reproduction details to the maintainer via email or GitHub Private Vulnerability Reporting.

---

## Built-In Security Controls

Nutrify implements multiple defensive layers in its API and pipelines:

1. **SSRF Protection on `/analyze`**:
   - Only secure `https://` URLs are accepted for remote meal photos.
   - Hostnames are resolved to IP addresses and verified against private (RFC 1918), loopback, link-local, and reserved ranges. Any request targeting `127.0.0.1`, `localhost`, `10.x.x.x`, `169.254.169.254` (cloud metadata), or internal subnets is blocked with HTTP 400.

2. **No Client-Controlled Microservice Endpoints**:
   - The `/analyze` endpoint ignores client-supplied `remote_url` parameters. Remote model endpoints (`REMOTE_MODEL_URL`, `QWEN_VLLM_BASE_URL`) can only be configured server-side via trusted environment variables.

3. **Payload & Image Content Validation**:
   - Base64 payloads are capped at 15MB (`MAX_IMAGE_BASE64_CHARS = 15_000_000`).
   - Images are validated using Pillow for permitted formats (`JPEG`, `PNG`, `WEBP`) and capped at a maximum of `4096 x 4096` pixels to prevent decompression bombs.

4. **Information Leakage Prevention**:
   - Production exception handlers suppress raw stack traces and internal file paths. Unhandled errors return a generic message along with a unique `request_id` for server-side log correlation.
   - Image base64 strings and raw image bytes are strictly excluded from logging statements.

5. **Production Deployment Note**:
   - In-memory rate limiting (`RATE_LIMIT_PER_MINUTE`) is provided for development defense. Production systems should be placed behind a dedicated API Gateway (Nginx, Cloudflare, Envoy, or AWS API Gateway) with TLS termination and web application firewall (WAF) rules.
