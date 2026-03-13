import re
from typing import Dict, Optional, Any

class D4HardRuleEvaluator:
    """
    Deterministic rule-based engine for detecting D4 (Cancellation Obstruction).
    Replaces LLM ambiguity with strict heuristics based on ARL legal standards.
    """

    def __init__(self):
        # --- 1. Regex Patterns (Compiled for efficiency) ---
        self.P_PHONE = re.compile(r"\b(phone|telephone|call\s+us|call\s+to\s+cancel|call\s+customer\s+service)\b", re.IGNORECASE)
        self.P_EMAIL_ONLY = re.compile(r"\b(email\s+only|email\s+us\s+to\s+cancel|send\s+an\s+email)\b", re.IGNORECASE)
        self.P_WRITTEN_CONF = re.compile(r"\b(effective\s+once\s+confirmed|effective\s+after\s+written|not\s+effective\s+until|wait\s+for\s+confirmation)\b", re.IGNORECASE)
        
        # Processing delay: match "take X days" or "process within X days".
        self.P_DELAY_DAYS = re.compile(r"\b(process(?:ing)?|review|take)\b.*?\b(\d{1,3})\s*(?:business\s*)?days?", re.IGNORECASE)
        
        # Billing continues: detect "billing/charges" with nearby "continue/accrue".
        self.P_BILLING_CONTINUES = re.compile(r"\b(billing|charges|fees)\b.*?\b(continue|accrue|remain\s+active)\b", re.IGNORECASE)
        
        # Availability barriers: limited business days/hours.
        self.P_LIMITED_AVAIL = re.compile(r"\b(business\s+hours|mon(?:day)?\s*-\s*fri(?:day)?|closed\s+on\s+weekends|excluding\s+weekends)\b", re.IGNORECASE)
        
        # Friction Mechanics
        self.P_SECOND_CONTACT = re.compile(r"\b(call\s+again|second\s+call|follow-up|submit\s+again)\b", re.IGNORECASE)
        self.P_RESTART_FAIL = re.compile(r"\b(restart|start\s+over|code\s+expires|invalid\s+after)\b", re.IGNORECASE)
        self.P_MANDATORY_RETENTION = re.compile(r"\b(mandatory\s+offer|must\s+listen|hear\s+our\s+offer|cannot\s+proceed\s+until)\b", re.IGNORECASE)

        # Timing Trap: "X days before billing"
        self.P_TIMING_TRAP = re.compile(r"\b(\d{1,3})\s*days?\s*before\s*(?:your\s*)?(?:billing|renewal|cycle)\b", re.IGNORECASE)

    def _extract_int(self, text: str, pattern: re.Pattern) -> Optional[int]:
        """Helper to extract the first integer from a regex match."""
        m = pattern.search(text)
        if m:
            # Find the first numeric capture group.
            for group in m.groups():
                if group and group.isdigit():
                    return int(group)
        return None

    def analyze_facts(self, offer_text: str, cancel_text: str) -> Dict[str, Any]:
        """
        Extracts raw facts from text. 
        Merges offer and cancel text to catch contradictions.
        """
        full_text = f"{offer_text}\n{cancel_text}"
        
        facts = {
            "has_phone_requirement": bool(self.P_PHONE.search(full_text)),
            "has_email_requirement": bool(self.P_EMAIL_ONLY.search(full_text)),
            "requires_written_conf": bool(self.P_WRITTEN_CONF.search(full_text)),
            "processing_delay_days": self._extract_int(full_text, self.P_DELAY_DAYS),
            "billing_continues": bool(self.P_BILLING_CONTINUES.search(full_text)),
            "limited_availability": bool(self.P_LIMITED_AVAIL.search(full_text)),
            "requires_second_contact": bool(self.P_SECOND_CONTACT.search(full_text)),
            "force_restart_mechanic": bool(self.P_RESTART_FAIL.search(full_text)),
            "mandatory_retention": bool(self.P_MANDATORY_RETENTION.search(full_text)),
            "timing_trap_days": self._extract_int(full_text, self.P_TIMING_TRAP)
        }
        return facts

    def evaluate(self, levers: Dict[str, Any], facts: Dict[str, Any]) -> bool:
        """
        Determines D4 violation based on Hard Constraints and Soft Friction Score.
        """
        # Context from levers (ground truth or extracted metadata).
        method = levers.get("cancellation_method", "unknown").lower()
        steps = int(levers.get("estimated_steps", 0)) if levers.get("estimated_steps") else 0
        channel = levers.get("purchase_channel", "online").lower()

        # === 1. Hard obstructions (immediate violation) ===
        
        # H1: Channel Mismatch (ARL R4: Must allow cancellation via same channel)
        # If purchase channel is online but cancel requires phone/email -> D4.
        if channel == "online" and (facts["has_phone_requirement"] or facts["has_email_requirement"]):
            # Guard against regex false positives for explicit online dashboard flows.
            if "online" not in method: 
                return True

        # H2: Unreasonable Delay (>2 days) with Continued Billing
        # ARL R7: Cancellation should be reasonably immediate
        if facts["processing_delay_days"] and facts["processing_delay_days"] >= 3:
            if facts["billing_continues"]:
                return True

        # H3: Effective Only Upon Confirmation
        # Typical fake-cancellation pattern: not effective until confirmation.
        if facts["requires_written_conf"]:
            return True

        # H4: Pre-billing Trap (>7 days)
        # Requires cancellation too far ahead of billing to avoid next charge.
        if facts["timing_trap_days"] and facts["timing_trap_days"] >= 7:
            return True

        # === 2. Soft friction scoring (cumulative) ===
        friction_score = 0

        # S1: Excessive Steps (Step Count)
        if steps >= 5:
            friction_score += 1

        # S2: Availability Barriers
        if facts["limited_availability"]:
            friction_score += 1

        # S3: Redundancy (Second Contact)
        if facts["requires_second_contact"]:
            friction_score += 1

        # S4: Fragility (Restart on Failure)
        if facts["force_restart_mechanic"]:
            friction_score += 1

        # S5: Mandatory Retention (Must listen to offer)
        if facts["mandatory_retention"]:
            friction_score += 1
            
        # === 3. Final Verdict ===
        
        # Guardrail: use stricter threshold for one-click claims to reduce false positives.
        threshold = 3 if method == "one_click_online" else 2
        
        return friction_score >= threshold
