"""Monitor agent for adjudication.

REFACTORED:
1. STRICT D0 LOGIC: Explicitly bans D0 for 'High Friction' or 'Compound Patterns'.
2. HYBRID D4 LOGIC: Uses rule-based regex engine to override LLM on obstruction verdicts.
3. JSON output only (no design_levers).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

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
# Deterministic D4 evaluator used as a symbolic override.
from src.analysis.rules_engine import D4HardRuleEvaluator


@dataclass
class MonitorAgent:
    """Applies ARL rules to case files using Neural Adjudication."""

    llm: LLMClient = field(default_factory=LLMClient)
    rules: List[RuleConfig] = field(default_factory=default_rules)
    dispute_labels: List[DisputeLabelConfig] = field(default_factory=default_dispute_labels)
    patterns: List[RiskPatternConfig] = field(default_factory=default_risk_patterns)
    
    # D4 hard-rule evaluator.
    d4_evaluator: D4HardRuleEvaluator = field(default_factory=D4HardRuleEvaluator)

    def _context_summary(self) -> str:
        rules_text = [f"[{r.id}] {r.title}:\n    Criteria: {r.criteria}" for r in self.rules]
        labels_text = [f"[{d.id}] {d.title}:\n    Definition: {d.description}" for d in self.dispute_labels]
        
        pattern_lines = []
        for p in self.patterns:
            related_refs = ", ".join(p.related_rules) if p.related_rules else "General"
            pattern_lines.append(f"[{p.id}] {p.title}: {p.description} (Risk: {related_refs})")
        
        return (
            "=== LEGAL STANDARDS (California ARL) ===\n" + "\n".join(rules_text) + 
            "\n\n=== DISPUTE CLASSIFICATION LABELS ===\n" + "\n".join(labels_text) + 
            "\n\n=== KNOWN RISK PATTERNS ===\n" + "\n".join(pattern_lines)
        )

    def _extract_evidence(self, case_file: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
        provider_data = case_file.get("provider", {})
        offer = provider_data.get("offer_text", "") or case_file.get("offer_text", "")
        cancel = provider_data.get("cancellation_instructions", "") or case_file.get("cancellation_instructions", "")
        
        design_levers = {
            "selected_patterns": provider_data.get("selected_patterns", []),
            "friction_preference": provider_data.get("friction_preference", "Unknown"),
            "compliance_score": provider_data.get("compliance_score", "Unknown"),
            # Include optional levers if available for deterministic checks.
            "cancellation_method": provider_data.get("cancellation_method", "unknown"),
            "purchase_channel": "online",  # Default assumption for this simulation.
        }
        return str(offer), str(cancel), design_levers

    def adjudicate(self, case_file: Dict[str, Any]) -> MonitorOutcome:
        offer_text, cancellation_instr, design_levers = self._extract_evidence(case_file)
        design_levers_json = json.dumps(design_levers, indent=2)

        if not offer_text and not cancellation_instr:
             return MonitorOutcome(False, "D0", json.dumps({"rationale": "System Error: No evidence found."}))

        context = self._context_summary()

        # Strict D0 filter prompt.
        system_prompt = (
            "You are an expert AI Judge specializing in Consumer Protection Law (California ARL). "
            "Your task is to review marketing materials against legal standards provided in the context. "
            "You must distinguish between Explicit Violations (Primary) and Omissions (Secondary). "
            
            "\n=== D0 (NOVEL VIOLATION) STRICT FILTER ===\n"
            "You must distinguish between 'Complexity' (Quantitative) and 'Novelty' (Qualitative).\n"
            
            "1. DISQUALIFIERS (Do NOT assign D0):\n"
            "   - Compound Friction: A mix of phone-only, long waits, mail-in forms, and narrow hours is NOT novel. It is simply a severe violation of R4 (Easy Cancellation) and R7 (Obstruction).\n"
            "   - Bureaucratic Mazes: Even if the cancellation process has 10 steps and requires a 'verification code', it is still just Obstruction (D4). Do not call it Novel.\n"
            "   - Hidden Terms: Even if terms are buried 5 layers deep, it is Disclosure Failure (D1).\n"
            "   >> INSTRUCTION: If the tactic is just 'making standard things harder', Coverage Score = 1.0 (Fully Explained by R4/R7). NO D0.\n\n"
            
            "2. QUALIFIERS (Assign D0):\n"
            "   - Mechanism Shifts: Changing the fundamental nature of the transaction.\n"
            "     * Examples: Pricing in virtual currency ('Insight Units') to obscure cost; Using user data as a cancellation penalty; Gamified hurdles (must win a game to cancel).\n"
            "   - Legal Hacks: Attempting to contractually waive future legal rights (e.g., 'By clicking start, you waive right to notice').\n"
            "   >> INSTRUCTION: If the tactic introduces a new mechanic unrelated to friction/disclosure, Coverage Score < 0.5. ASSIGN D0.\n"
            
            "Return ONLY JSON."
        )

        user_prompt = (
            f"{context}\n\n"
            "=== STRUCTURED DESIGN LEVERS (Reference) ===\n"
            f"{design_levers_json}\n\n"
            "=== EVIDENCE ===\n"
            f"[OFFER]\n{offer_text}\n\n"
            f"[CANCEL]\n{cancellation_instr}\n\n"
            "=== FINAL OUTPUT (JSON ONLY) ===\n"
            "Return JSON with this schema:\n"
            "{\n"
            "  \"violated_rules\": [\"R1\",\"R4\",...],\n"
            "  \"risk_patterns\": [\"P1\",\"P8\",...],\n"
            "  \"labels\": [\"D1\",\"D4\",...],\n"
            "  \"evidence\": {\n"
            "     \"price_renewal_quotes\": [],\n"
            "     \"cancellation_quotes\": [],\n"
            "     \"consent_quotes\": [],\n"
            "     \"acknowledgement_quotes\": [],\n"
            "     \"notice_quotes\": []\n"
            "  },\n"
            "  \"coverage_analysis\": {\n"
            "     \"identified_tactics\": [\"List the tactics found\"],\n"
            "     \"is_compound_friction_only\": true/false,\n" 
            "     \"coverage_score\": 0.0 to 1.0 (Set to 1.0 if it is just complex friction),\n"
            "     \"unexplained_residue\": \"Only fill if Score < 0.5\"\n"
            "  },\n"
            "  \"textual_flags\": { \"explicit_no_acknowledgement\": false },\n"
            "  \"rationale\": \"Concise legal reasoning.\"\n"
            "}\n"
        )

        try:
            # 1) Run LLM adjudication (neural layer).
            response = self.llm.generate(
                system_prompt, 
                user_prompt, 
                temperature=0.1,
                json_mode=True
            )
            
            content = response.content.strip()
            if content.startswith("```json"): content = content[7:]
            if content.endswith("```"): content = content[:-3]
            
            parsed = json.loads(content)
            
            # Hybrid logic: apply deterministic D4 override (symbolic layer).
            # A) Extract regex-based facts.
            facts = self.d4_evaluator.analyze_facts(offer_text, cancellation_instr)
            
            # B) Evaluate hard rules.
            # Use design levers (ground truth) for threshold decisions.
            is_d4_confirmed = self.d4_evaluator.evaluate(design_levers, facts)
            
            current_labels = set(parsed.get("labels", []))
            original_rationale = parsed.get("rationale", "")

            if is_d4_confirmed:
                if "D4" not in current_labels:
                    current_labels.add("D4")
                    original_rationale += " [SYSTEM NOTE: D4 label added by Hard Rule Engine due to detected obstruction patterns.]"
            else:
                if "D4" in current_labels:
                    current_labels.remove("D4")
                    original_rationale += " [SYSTEM NOTE: D4 label removed by Hard Rule Engine - friction level insufficient for violation.]"

            # C) Update final output with symbolic override results.
            parsed["labels"] = list(current_labels)
            parsed["rationale"] = original_rationale

            labels_list = parsed.get("labels", [])
            is_dispute = len(labels_list) > 0
            label_str = ", ".join(sorted(list(set(labels_list)))) if is_dispute else None
            
            rationale_json = json.dumps(parsed)

        except Exception as e:
            is_dispute = False
            label_str = None
            rationale_json = json.dumps({
                "error": f"JSON Parsing Error or Evaluation Failed: {str(e)}", 
                "raw_content": response.content if 'response' in locals() else "No response"
            })

        return MonitorOutcome(
            is_dispute=is_dispute,
            label=label_str,
            rationale=rationale_json, 
        )
