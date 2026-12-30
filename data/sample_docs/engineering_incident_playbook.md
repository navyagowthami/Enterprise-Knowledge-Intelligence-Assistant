# Engineering Incident Response Playbook

**Document ID:** ENG-RUN-2025-07  
**Department:** Engineering  
**On-Call Rotation:** PagerDuty Primary & Secondary  
**Last Tested:** Q3 2025 GameDay

## 1. Severity Levels and Response SLAs

Every production issue is classified into a severity level that defines response time, escalation, and communication cadence:

- **SEV-1 (Critical Outage):** Complete outage or severe degradation impacting >25% of customers, active security breach, or data loss.
  - **Response SLA:** **15 minutes** to acknowledge and assign an **Incident Commander (IC)**.
  - **Updates:** External status page update every 30 minutes and internal Slack war-room (`#inc-sev1`) update every 15 minutes.
  - **Escalation:** VP of Engineering and Support Lead are paged automatically if unacknowledged at 10 minutes.
- **SEV-2 (Major Degradation):** Core feature impaired for a subset of customers or high error rate with workaround available.
  - **Response SLA:** **30 minutes** to acknowledge and begin triage.
  - **Updates:** Status updates every 60 minutes until mitigated.
- **SEV-3 (Minor Issue):** Non-critical bug, cosmetic issue, or internal tooling degradation. Addressed during business hours within 1 business day.

## 2. Incident Roles and Containment Workflow

1. **Incident Commander (IC):** Coordinates triage, delegates tasks, protects engineers from interruption, and declares mitigation/resolution.
2. **Operations Lead:** Executes rollbacks, traffic shifts, feature flag kills, and Kubernetes pod restarts.
3. **Communications Lead:** Posts status page notices, updates Customer Success, and tracks stakeholder questions.

**Golden Rule of Mitigation:** Prefer restoring service quickly (rollback the latest deployment, disable a feature flag, or fail over traffic) before performing deep root-cause debugging.

## 3. Post-Incident Reviews (PIR)

Every SEV-1 and SEV-2 incident requires a **blameless post-incident review (PIR)** published in the Engineering wiki **within 48 hours** of incident resolution.

Each PIR document must include:
- Executive summary and customer impact window
- Minute-by-minute UTC timeline from detection to resolution
- Contributing technical and process factors (focus on systems, never individuals)
- Concrete action items with named owners, Jira ticket IDs, and due dates (P0 items due within 2 weeks)

## 4. Service Level Objectives (SLOs) and Error Budgets

- **Tier-1 APIs (Auth, Core Ingestion, Search):** Target **99.95% uptime SLA** measured over a rolling 30-day window (approximately 21.6 minutes of allowed downtime per month).
- **Tier-2 APIs (Reporting, Exports, Webhooks):** Target 99.9% uptime SLA.
- **Error budget policy:** If a Tier-1 service consumes more than 80% of its monthly **error budget**, non-critical feature releases are frozen until reliability action items restore stability. Once 100% of the budget is exhausted, the team shifts 100% of sprint capacity to reliability hardening, observability, and canary rollback automation.

## 5. Deployment Safety & Change Freeze Windows

All production deployments use automated canary rollouts (5% -> 25% -> 100% traffic) with automatic rollback if HTTP 5xx error rates exceed 1% or p95 latency increases by more than 40% over 5 consecutive minutes. Change freezes occur during major customer billing cycles and the final week of December unless approved by the VP of Engineering.
