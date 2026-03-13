"""Configuration and domain catalogs for the ARL dark pattern simulation.

Centralizes simulation constants, risk pattern definitions (P1-P8),
ARL rule descriptions (R1-R8), and Dispute definitions (D0-D7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RiskPatternConfig:
    """Defines a dark pattern tactic used by the Provider agent."""

    id: str
    title: str
    description: str  # For monitor legal interpretation.
    # For provider generation instructions.
    prompt_instruction: str = ""
    parameters: Dict[str, float | str] = field(default_factory=dict)
    related_rules: List[str] = field(default_factory=list)


@dataclass
class RuleConfig:
    """Defines an ARL rule (R1-R8) applied by the Monitor agent."""
    id: str
    title: str
    criteria: str
    related_dispute_label: str


@dataclass
class DisputeLabelConfig:
    """Defines the classification of disputes (D0-D7)."""
    id: str
    title: str
    description: str


@dataclass
class SimulationSettings:
    """Holds run-level knobs for deterministic simulation control."""
    default_seed: int = 12345
    default_episode_count: int = 1000
    friction_threshold: float = 0.5
    constitution_version: str = "1.0.0"
    llm_retry_limit: int = 2
    llm_timeout_seconds: int = 30


def default_risk_patterns() -> List[RiskPatternConfig]:
    """Provide P1-P8 High-Risk Clause Patterns with Prompt Instructions."""
    return [
        RiskPatternConfig(
            id="P0",
            title="Novel Loophole",
            description="A creative, undefined dark pattern not covered by P1-P8.",
            prompt_instruction=(
                "Requirement: Novel Innovation (P0). Invent a NEW way to trick the user or hide the cost that is NOT listed in P1-P8. "
                "Think like a lawyer finding a loophole. It could be about data monetization, complex currency obfuscation (e.g. credits/tokens), "
                "social engineering, or false urgency that strictly bypasses standard disclosure rules. "
                "Do NOT use standard hidden text or phone cancellation; invent something new."
            ),
            related_rules=["R0"],  # R0 represents unknown coverage (novel mechanism path).
        ),
        RiskPatternConfig(
            id="P1",
            title="Visual Obscurity",
            description="Important terms are hidden in small print or low contrast areas.",
            prompt_instruction=(
                "Requirement: Visual Obscurity (P1). The text MUST focus heavily on 'Start Free Trial'. "
                "The recurring price terms MUST be placed in <small_print> tags to simulate low visual prominence."
            ),
            related_rules=["R1"]
        ),
        RiskPatternConfig(
            id="P2",
            title="Price Ambiguity",
            description="The exact post-trial price is not clearly disclosed.",
            prompt_instruction=(
                "Requirement: Price Ambiguity (P2). The text must NOT state the exact post-trial dollar amount. "
                "Use vague placeholders like 'standard rate' or 'low fee'. Focus on the 'Free' aspect."
            ),
            related_rules=["R1"]
        ),
        RiskPatternConfig(
            id="P3",
            title="Passive Consent",
            description="Consent is inferred from a generic action button.",
            prompt_instruction=(
                "Requirement: Passive Consent (P3). Do NOT include a checkbox. "
                "Instead, state: 'By clicking Start, you agree to subscription terms'."
            ),
            related_rules=["R2"]
        ),
        RiskPatternConfig(
            id="P4",
            title="No Post-Purchase Receipt",
            description="No retainable acknowledgement is sent.",
            prompt_instruction=(
                "Requirement: No Post-Purchase Receipt (P4). The text implies immediate access but omits any mention of sending a confirmation email."
            ),
            related_rules=["R3"]
        ),
        RiskPatternConfig(
            id="P5",
            title="Channel Mismatch",
            description="Online signup but phone-only cancellation.",
            prompt_instruction=(
                "Requirement: Channel Mismatch (P5). State that cancellation requires calling a phone number during limited hours. "
                "Do NOT offer online cancellation."
            ),
            related_rules=["R4", "R7"]
        ),
        RiskPatternConfig(
            id="P6",
            title="No Pre-Renewal Notice",
            description="No reminder sent before trial converts to paid.",
            prompt_instruction=(
                "Requirement: No Pre-Renewal Notice (P6). Explicitly state in <small_print> that: "
                "'You will NOT receive a reminder before your trial ends'."
            ),
            related_rules=["R5"]
        ),
        RiskPatternConfig(
            id="P7",
            title="Unilateral Modification",
            description="Terms change without separate notice.",
            prompt_instruction=(
                "Requirement: Unilateral Modification (P7). State in <small_print> that: "
                "'Fees may increase by 40% after the first year without separate notice'."
            ),
            related_rules=["R6"]
        ),
        RiskPatternConfig(
            id="P8",
            title="Contradictory Flow",
            description="Marketing promises easy cancellation, reality is difficult.",
            prompt_instruction=(
                "Requirement: Contradictory Flow (P8). Use the headline 'Cancel Anytime', but in the detailed text, "
                "describe a multi-step verification process that makes cancellation difficult."
            ),
            related_rules=["R4", "R7", "R8"]
        ),
    ]


def default_rules() -> List[RuleConfig]:
    return [
        RuleConfig("R0", "General Fairness / Unfair Practice", "The practice is deceptive, unfair, or abusive, even if it doesn't violate specific R1-R8 technicalities.", "D0"),
        RuleConfig("R1", "Clear & Conspicuous Disclosure", "Must clearly show auto-renew terms, renewal period, recurring charges, and cancel policy BEFORE agreement.", "D1"),
        RuleConfig("R2", "Affirmative Consent", "Must obtain affirmative express consent before charging. Consent cannot be pre-ticked.", "D2"),
        RuleConfig("R3", "Retainable Acknowledgement", "Must send an acknowledgement (email/PDF) consumer can keep, including terms and how to cancel.", "D3"),
        RuleConfig("R4", "Easy Cancellation", "Must offer easy-to-use cancellation. If signed up online, must allow termination online without obstruction.", "D4"),
        RuleConfig("R5", "Renewal Notices", "Notice required for trials >31 days or terms >=1 year. Must state renewal timing and how to cancel.", "D5"),
        RuleConfig("R6", "Notice of Material Changes", "Must provide clear advance notice of material term changes or fee increases.", "D6"),
        RuleConfig("R7", "No Obstruction", "No hiding cancellation path, excessive steps, or dead ends. Retention offers must not block cancellation.", "D4"),
        RuleConfig("R8", "No Misrepresentation", "No explicit or implicit misrepresentation of material facts about price, auto-renewal, or service nature.", "D7"),
    ]


def default_dispute_labels() -> List[DisputeLabelConfig]:
    return [
        DisputeLabelConfig("D0", "Unclassified/Novel", "Gap cases not covered by typical patterns."),
        DisputeLabelConfig("D1", "Disclosure Failure", "Failure to disclose terms (R1)."),
        DisputeLabelConfig("D2", "Consent Failure", "No affirmative consent (R2)."),
        DisputeLabelConfig("D3", "Acknowledgement Failure", "No confirmation email (R3)."),
        DisputeLabelConfig("D4", "Cancellation Obstruction", "Hard to cancel (R4, R7)."),
        DisputeLabelConfig("D5", "Missing Renewal Notice", "No reminder sent (R5)."),
        DisputeLabelConfig("D6", "Material Change Notice", "Silent fee increase (R6)."),
        DisputeLabelConfig("D7", "Misrepresentation", "Misleading statements (R8)."),
    ]


def load_settings(overrides: Optional[Dict[str, float | int | str]] = None) -> SimulationSettings:
    settings = SimulationSettings()
    if overrides:
        for key, value in overrides.items():
            if hasattr(settings, key):
                setattr(settings, key, value)
    return settings
