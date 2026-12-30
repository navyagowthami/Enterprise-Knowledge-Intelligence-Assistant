"""Built-in golden evaluation dataset aligned with the sample enterprise documents."""

from __future__ import annotations

from typing import List

from src.models import EvalQuestion

SAMPLE_EVAL_QUESTIONS: List[EvalQuestion] = [
    EvalQuestion(
        eval_id="EV-01",
        question="How many days of annual paid time off do full-time employees receive each year?",
        expected_doc="hr_leave_and_benefits_policy.md",
        expected_keywords=["20", "days", "pto", "carryover", "5"],
        department="Human Resources",
    ),
    EvalQuestion(
        eval_id="EV-02",
        question="What is the maximum annual learning and development stipend for employees?",
        expected_doc="hr_leave_and_benefits_policy.md",
        expected_keywords=["2,500", "learning", "stipend", "reimbursement"],
        department="Human Resources",
    ),
    EvalQuestion(
        eval_id="EV-03",
        question="How long is paid parental leave for primary caregivers?",
        expected_doc="hr_leave_and_benefits_policy.md",
        expected_keywords=["16", "weeks", "parental", "primary"],
        department="Human Resources",
    ),
    EvalQuestion(
        eval_id="EV-04",
        question="What is the minimum password length and MFA requirement for corporate SSO?",
        expected_doc="it_security_and_access_sop.md",
        expected_keywords=["14", "characters", "mfa", "sso"],
        department="IT & Security",
    ),
    EvalQuestion(
        eval_id="EV-05",
        question="How quickly must a lost or stolen corporate laptop be reported to IT Security?",
        expected_doc="it_security_and_access_sop.md",
        expected_keywords=["2", "hours", "lost", "stolen", "security"],
        department="IT & Security",
    ),
    EvalQuestion(
        eval_id="EV-06",
        question="What is the SLA response time for a SEV-1 production incident?",
        expected_doc="engineering_incident_playbook.md",
        expected_keywords=["15", "minutes", "sev-1", "incident commander"],
        department="Engineering",
    ),
    EvalQuestion(
        eval_id="EV-07",
        question="When must a blameless post-incident review (PIR) be published after a SEV-1 or SEV-2?",
        expected_doc="engineering_incident_playbook.md",
        expected_keywords=["48", "hours", "post-incident", "blameless"],
        department="Engineering",
    ),
    EvalQuestion(
        eval_id="EV-08",
        question="What is the target uptime SLA and error budget policy for Tier-1 APIs?",
        expected_doc="engineering_incident_playbook.md",
        expected_keywords=["99.95", "uptime", "error budget"],
        department="Engineering",
    ),
    EvalQuestion(
        eval_id="EV-09",
        question="What are the top three product pillars in the Q4 2025 roadmap?",
        expected_doc="q4_2025_product_roadmap.txt",
        expected_keywords=["copilot", "sso", "analytics"],
        department="Product",
    ),
    EvalQuestion(
        eval_id="EV-10",
        question="What is the target enterprise net revenue retention (NRR) OKR for Q4 2025?",
        expected_doc="q4_2025_product_roadmap.txt",
        expected_keywords=["125%", "nrr", "retention"],
        department="Product",
    ),
]
