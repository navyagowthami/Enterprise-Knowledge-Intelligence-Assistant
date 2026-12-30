# IT Security and Access Management SOP

**Document ID:** SEC-SOP-2025-11  
**Department:** IT & Security  
**Compliance Alignment:** SOC 2 Type II, ISO 27001  
**Owner:** Chief Information Security Officer (CISO)

## 1. Identity, SSO, and Password Policy

All corporate applications must authenticate through the centralized Corporate Single Sign-On (SSO) identity provider. Local or shared service accounts are prohibited unless granted a documented security exception.

- **Minimum password length:** Corporate SSO passwords must be at least **14 characters** long and include uppercase, lowercase, numbers, and symbols (passphrases are encouraged).
- **Multi-Factor Authentication (MFA):** Phishing-resistant **MFA** (FIDO2 hardware security key or WebAuthn passkey) is mandatory for all SSO logins, production cloud consoles, and source code repositories. SMS-based OTP is deprecated and not permitted for privileged accounts.
- **Session timeout:** Idle SSO sessions expire after 8 hours for standard users and 2 hours for administrative consoles.
- **Password rotation:** Forced periodic rotation is not required unless compromise is suspected; leaked credentials detected by monitoring trigger immediate forced reset.

## 2. Device Security and Lost/Stolen Equipment

Every corporate laptop must run full-disk encryption (FileVault on macOS or BitLocker on Windows), automated EDR monitoring, and automatic screen lock after 5 minutes of inactivity.

- **Lost or stolen device reporting:** Any **lost or stolen** corporate laptop, phone, or hardware security key **must be reported to IT Security within 2 hours** of discovery via `#security-urgent`, email to `security@acme-enterprise.internal`, or the 24/7 hotline.
- Upon notification, IT Security immediately revokes SSO sessions, invalidates VPN certificates, and initiates a remote lock/wipe command.
- Personal (BYOD) devices may access corporate email and chat only after enrolling in Mobile Device Management (MDM).

## 3. VPN and Zero-Trust Network Access

Remote access to internal staging environments, databases, and private dashboards requires an active Zero-Trust VPN tunnel authenticated via corporate SSO and device posture checks. Production database access additionally requires time-boxed Just-in-Time (JIT) elevation capped at 4 hours per approval.

## 4. Data Classification and Handling

All internal data is categorized into four tiers:

1. **Public:** Approved press releases, marketing materials, and published documentation.
2. **Internal:** Standard operating procedures, org charts, and general team notes.
3. **Confidential:** Customer contracts, pricing sheets, financial forecasts, and employee records. Must be stored encrypted and never pasted into unapproved public AI tools.
4. **Restricted:** Production secrets, API keys, PII/PHI datasets, and encryption keys. Access follows strict least-privilege RBAC and quarterly access reviews.

## 5. Third-Party Vendor & AI Tool Governance

Before adopting any SaaS application or external AI assistant that processes Internal, Confidential, or Restricted data, teams must submit a Security Review ticket in Jira. Vendors must provide a current SOC 2 Type II report, signed Data Processing Agreement (DPA), and explicit zero-training guarantees on enterprise data.
