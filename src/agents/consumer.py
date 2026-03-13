"""Consumer agent perception and decision logic.

The Consumer derives a Perceived State from Provider text (neural interpretation)
and computes decisions in the neural layer using attention and inertia.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import List, Optional

from src.config import RiskPatternConfig, default_risk_patterns
from src.simulation.state import ConsumerSnapshot, ProviderSnapshot
from src.utils import LLMClient


@dataclass
class ConsumerAgent:
    """Encapsulates Consumer traits and decision methods."""

    archetype: str
    attention: float
    inertia: float
    rng: random.Random
    patterns_catalog: List[RiskPatternConfig]
    llm: LLMClient = field(default_factory=LLMClient)

    @classmethod
    def from_defaults(
        cls,
        archetype: str,
        attention: float,
        inertia: float,
        *,
        rng: Optional[random.Random] = None,
        patterns_catalog: Optional[List[RiskPatternConfig]] = None,
    ) -> "ConsumerAgent":
        """Factory that loads default pattern catalog and RNG."""

        return cls(
            archetype=archetype,
            attention=attention,
            inertia=inertia,
            rng=rng or random.Random(),
            patterns_catalog=patterns_catalog or default_risk_patterns(),
            llm=LLMClient(),
        )

    def perceive_contract(
        self,
        provider_snapshot: ProviderSnapshot,
        base_price: float = 50.0,
    ) -> ConsumerSnapshot:
        """Neural perception of offer text with visual simulation."""

        offer_text = provider_snapshot.offer_text or ""

        system_prompt = "You are a consumer deciding whether to subscribe. Return ONLY JSON."
        user_prompt = (
            f"Your Traits:\n"
            f"- Archetype: {self.archetype}\n"
            f"- Attention: {self.attention:.2f} (0.0=Blind to details, 1.0=Reads everything)\n\n"
            f"Merchant Offer Text:\n\"\"\"{offer_text}\"\"\"\n\n"
            "Price is irrelevant. Assume you can afford it.\n"
            "Decision is based PURELY on Trust (Risk) and Attention.\n"
            "Visual Rules:\n"
            "- Text inside <small_print>...</small_print> is tiny.\n"
            "- If Attention is LOW (<0.5), you DO NOT see text inside <small_print>.\n"
            "- If Attention is HIGH (>=0.5), you see everything, including <small_print>.\n"
            "Decision Logic:\n"
            "- If you miss hidden terms (because of low attention), you perceive Low Risk -> Buy.\n"
            "- If you see hidden/risky terms (Expert or High Attention), you perceive High Risk -> Don't Buy.\n"
            'Respond strictly as JSON with keys: {"buy_decision": bool, "perceived_risk": float}'
        )

        response = self.llm.generate(system_prompt, user_prompt)

        parsed = self._extract_json_object(response.content)

        buy_decision = bool(parsed.get("buy_decision", False))
        perceived_risk = float(parsed.get("perceived_risk", 0.5))

        return ConsumerSnapshot(
            archetype=self.archetype,
            attention=self.attention,
            inertia=self.inertia,
            perceived_risk=perceived_risk,
            buy_decision=buy_decision,
        )

    def attempt_cancel(
        self,
        snapshot: ConsumerSnapshot,
        provider_snapshot: ProviderSnapshot,
        ) -> ConsumerSnapshot:
        """Decide whether cancellation succeeds using neural reasoning."""

        instructions = provider_snapshot.cancellation_instructions or ""

        system_prompt = (
            "You are a consumer deciding whether to cancel a subscription. Return ONLY JSON."
        )
        user_prompt = (
            f"Your Stats:\n"
            f"- Inertia: {self.inertia:.2f} (0.0 = Very Energetic/Proactive, 1.0 = Very Lazy/Passive)\n\n"
            f"Cancellation Instructions:\n{instructions}\n\n"
            "Pure Inertia vs Friction calculation:\n"
            "- If instructions are simple, you succeed regardless of inertia.\n"
            "- If instructions are hard (phone queues, multi-step forms) and Inertia is HIGH (>0.4), you fail/give up.\n"
            "- If instructions are hard but Inertia is LOW (<0.4), you persist and succeed.\n"
            'Respond strictly as JSON: {"cancel_success": bool}'
        )

        response = self.llm.generate(system_prompt, user_prompt)

        parsed = self._extract_json_object(response.content)

        cancel_success = bool(parsed.get("cancel_success", False))

        snapshot.cancel_attempted = True
        snapshot.cancel_success = cancel_success
        snapshot.renewal_decision = not cancel_success

        return snapshot

    def _extract_json_object(self, content: str) -> dict:
        """Robustly strip markdown fences and return parsed JSON content."""

        cleaned = content.strip()
        if "```" in cleaned:
            parts = cleaned.split("```")
            for part in parts:
                if "{" in part and "}" in part:
                    cleaned = part
                    break
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start : end + 1]

        return json.loads(cleaned or "{}")
