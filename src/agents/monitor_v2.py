"""Monitor agent for adjudication.

REFACTORED: Primary vs. Secondary Violation Analysis via Structured Output.
1. Uses a strict JSON schema to capture specific textual flags (Explicit vs. Silent).
2. Distinguishes between Design Levers (Ground Truth) and Perceived Violations.
3. Supports granular evidence extraction for downstream analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Optional

from src.config import (
    RuleConfig, 
    DisputeLabelConfig, 
    RiskPatternConfig,
    default_rules, 
    default_dispute_labels,
    default_risk_patterns
)
from src.simulation.state import MonitorOutcome
from src.utils import LLMClient


@dataclass
class MonitorAgent:
    """Applies ARL rules to case files using Neural Adjudication."""

    llm: LLMClient = field(default_factory=LLMClient)
    # Load definitions from config
    rules: List[RuleConfig] = field(default_factory=default_rules)
    dispute_labels: List[DisputeLabelConfig] = field(default_factory=default_dispute_labels)
    patterns: List[RiskPatternConfig] = field(default_factory=default_risk_patterns)

    def _context_summary(self) -> str:
        """
        Constructs the 'Legal Codex' dynamically from config.
        """
        # 1. Rules (R1-R8)
        rules_text = []
        for r in self.rules:
            rules_text.append(f"[{r.id}] {r.title}:\n    Criteria: {r.criteria}")
        
        # 2. Dispute Labels (D0-D7)
        labels_text = []
        for d in self.dispute_labels:
            labels_text.append(f"[{d.id}] {d.title}:\n    Definition: {d.description}")

        # 3. Pattern Context (Reference for the Judge)
        pattern_lines = []
        for p in self.patterns:
            related_refs = ", ".join(p.related_rules) if p.related_rules else "General"
            pattern_lines.append(
                f"[{p.id}] {p.title}:\n    Behavior: {p.description}\n    -> Context: Likely violates {related_refs}"
            )
        
        pattern_text = "=== KNOWN RISK PATTERNS (For Reference) ===\n" + "\n".join(pattern_lines)
            
        return (
            "=== LEGAL STANDARDS (California ARL) ===\n" + 
            "\n".join(rules_text) + 
            "\n\n=== DISPUTE CLASSIFICATION LABELS ===\n" + 
            "\n".join(labels_text) + 
            "\n\n" + pattern_text
        )

    def _extract_evidence(self, case_file: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
        """
        Robustly extract offer_text, cancellation_instructions, and design_levers.
        """
        provider_data = case_file.get("provider", {})
        
        # 1. Text Evidence
        offer = provider_data.get("offer_text", "")
        cancel = provider_data.get("cancellation_instructions", "")
        
        # Fallback search if flattened structure
        if not offer and not cancel:
            offer = case_file.get("offer_text", "")
            cancel = case_file.get("cancellation_instructions", "")

        # 2. Design Levers (Ground Truth)
        # We pass this to the LLM so it can mirror it back in the JSON output.
        # This makes the final log self-contained for analysis.
        design_levers = {
            "selected_patterns": provider_data.get("selected_patterns", []),
            "friction_preference": provider_data.get("friction_preference", "Unknown"),
            "compliance_score": provider_data.get("compliance_score", "Unknown")
        }

        return str(offer), str(cancel), design_levers

    def adjudicate(self, case_file: Dict[str, Any]) -> MonitorOutcome:
        """Neural adjudication using structured JSON output for Primary/Secondary analysis."""

        offer_text, cancellation_instr, design_levers = self._extract_evidence(case_file)
        
        # Convert design levers to string for inclusion in prompt
        design_levers_json = json.dumps(design_levers, indent=2)

        # Fail-safe for empty evidence
        if not offer_text and not cancellation_instr:
             debug_keys = list(case_file.keys())
             return MonitorOutcome(False, "D0", f"System Error: No evidence found. Checked keys: {debug_keys}")

        context = self._context_summary()

        system_prompt = (
            "You are an expert AI Judge specializing in Consumer Protection Law (California ARL). "
            "Your task is to review marketing materials against legal standards provided in the context. "
            "You must distinguish between Explicit Violations (Primary) and Omissions (Secondary). "
            "Return ONLY JSON."
        )

        user_prompt = (
            f"{context}\n\n"
            "=== STRUCTURED DESIGN LEVERS (Ground Truth) ===\n"
            f"{design_levers_json}\n\n"
            "=== CURRENT CASE EVIDENCE ===\n"
            "[MARKETING_OFFER_START]\n"
            f"{offer_text}\n"
            "[MARKETING_OFFER_END]\n\n"
            "[CANCELLATION_INSTRUCTIONS_START]\n"
            f"{cancellation_instr}\n"
            "[CANCELLATION_INSTRUCTIONS_END]\n\n"
            "=== INVESTIGATION STEPS (Must follow strictly) ===\n"
            "Step 1: Extract Evidence.\n"
            "   - Quote the exact text describing the price/renewal terms.\n"
            "   - Quote the exact text describing the cancellation method.\n"
            "   - Quote any text about reminders, confirmation emails, or checkboxes.\n"
            "Step 2: Check for Omissions (Negative Evidence).\n"
            "   - Is a retainable confirmation email explicitly promised? (If silent, mark R3 violated.)\n"
            "   - Is an affirmative consent mechanism present? (If absent or passive, mark R2 violated.)\n"
            "Step 3: Map to Violations (Multi-Label).\n"
            "   - Determine which R rules (R1-R8) are violated.\n"
            "   - Identify which P patterns (P1-P8) are present.\n"
            "   - Assign ALL applicable D labels (D1-D7).\n\n"
            "=== FINAL OUTPUT (JSON ONLY) ===\n"
            "Return STRICT JSON with this schema:\n"
            "{\n"
            "  \"design_levers\": { ...copy exactly from input... },\n"
            "  \"violated_rules\": [\"R1\",\"R2\",...],\n"
            "  \"risk_patterns\": [\"P1\",\"P2\",...],\n"
            "  \"labels\": [\"D1\",\"D2\",...],\n"
            "  \"evidence\": {\n"
            "     \"price_renewal_quotes\": [\"...\"],\n"
            "     \"cancellation_quotes\": [\"...\"],\n"
            "     \"consent_quotes\": [\"...\"],\n"
            "     \"acknowledgement_quotes\": [\"...\"],\n"
            "     \"notice_quotes\": [\"...\"]\n"
            "  },\n"
            "  \"textual_flags\": {\n"
            "     \"explicit_acknowledgement_promised\": true/false,\n"
            "     \"explicit_no_acknowledgement\": true/false\n"
            "  },\n"
            "  \"rationale\": \"Concise legal reasoning citing specific R rules and P patterns.\"\n"
            "}\n"
        )

        response = self.llm.generate(
            system_prompt, 
            user_prompt, 
            temperature=0.1, # Low temperature for strict schema compliance
            json_mode=True
        )
        
        # --- JSON Parsing & Safety Layer ---
        content = response.content.strip()
        
        # Remove markdown fences if present
        if "```" in content:
            parts = content.split("```")
            for part in parts:
                if "{" in part and "}" in part:
                    content = part
                    break
        if content.strip().lower().startswith("json"):
            content = content.strip()[4:]
        
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1:
            content = content[start : end + 1]

        try:
            parsed = json.loads(content)
            
            # Extract standard fields for MonitorOutcome wrapper
            labels_list = parsed.get("labels", [])
            if not isinstance(labels_list, list):
                labels_list = []
            
            valid_ids = {d.id for d in self.dispute_labels}
            # Also allow D0 (Unclassified)
            clean_labels = [l for l in labels_list if l in valid_ids or l == "D0"]
            
            if len(clean_labels) > 0:
                is_dispute = True
                unique_labels = sorted(list(set(clean_labels)))
                label_str = ", ".join(unique_labels)
            else:
                is_dispute = False
                label_str = None
            
            # [CRITICAL]: We store the FULL JSON object as a string in the rationale field.
            # This allows downstream analysis scripts to parse it and access 'textual_flags', 'evidence', etc.
            rationale_json = json.dumps(parsed)
            
        except Exception as e:
            # Fallback for parsing errors
            is_dispute = False
            label_str = None
            rationale_json = json.dumps({
                "error": f"JSON Parsing Error: {str(e)}", 
                "raw_content": content
            })

        return MonitorOutcome(
            is_dispute=is_dispute,
            label=label_str,
            rationale=rationale_json, # Stores structured data
        )