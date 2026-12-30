# Login, SSO, and MFA Troubleshooting Guide

## Purpose and Scope
This guide covers the most common sign-in, password reset, Single Sign-On (SSO), and Multi-Factor Authentication (MFA) issues reported by customers across web and mobile apps. Follow each section in order before escalating to the Identity Engineering team.

## 1. Invalid Password and Account Lockout
Users are locked out for 15 minutes after 5 consecutive failed sign-in attempts. Ask the user to confirm their account email matches the registered workspace domain and has no trailing spaces. If they forgot their password, direct them to the "Forgot Password" link on the login page to request a reset link. Reset links expire after 30 minutes and can only be used once. If the reset email does not arrive within 5 minutes, ask the user to check spam/quarantine folders and allowlist `noreply@support.example.com`. Admins can manually unlock an account from Admin Console -> Users -> Security -> Unlock Account without waiting for the 15-minute cooldown.

## 2. MFA / Authenticator Code Failures
When a user reports "Invalid verification code" during login, the most frequent cause is clock drift on their mobile device. Instruct the user to enable automatic network date and time on iOS or Android and retry the next 6-digit TOTP code. If the user replaced or lost their phone, verify their identity through the secondary recovery process (approved workspace admin confirmation or verified support ticket from registered email), then clear existing MFA devices under Admin Console -> Users -> Security -> Reset MFA. On next sign-in, the user will be prompted to scan a new QR code and save fresh backup recovery codes.

## 3. SSO / SAML Sign-In Errors
For enterprise workspaces using Okta, Azure AD (Entra ID), or Google Workspace SAML, confirm the Assertion Consumer Service (ACS) URL and Entity ID match the values shown in Admin Console -> Authentication -> SSO Settings. Common error codes include:
- `SAML_EXPIRED_CERT`: The Identity Provider (IdP) X.509 signing certificate has expired and must be rotated in both the IdP and our SSO settings page.
- `SAML_NAMEID_MISMATCH`: The user's email attribute in the IdP does not match their existing account email.
- `SAML_USER_NOT_PROVISIONED`: Just-in-time (JIT) provisioning is disabled; an admin must invite the user first or enable JIT.

## 4. Redirect Loops, Blank Pages, and Browser Session Issues
If users see an infinite login redirect loop or a blank page immediately after authenticating, stale session cookies or browser extensions (ad blockers, privacy shields) are usually responsible. Ask the user to test in an incognito/private window, clear cookies and site data for the app domain, and disable third-party cookie blocking for SSO login flows. Also check whether the user is behind a strict corporate VPN or proxy that strips session headers.

## 5. Widespread Login Outages and Escalation
If 3 or more customers report identical login errors, HTTP 502/503 responses, or token validation failures within a short time window, treat it as a potential authentication incident rather than isolated user error. Check the Identity Service status page, confirm whether recent token signing key rotations occurred, capture the exact UTC timestamp, error code, and request correlation ID from affected tickets, and escalate immediately to the on-call Identity & Auth team with severity P1/High.
