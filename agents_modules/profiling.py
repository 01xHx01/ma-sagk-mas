# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List

# ===================================================================
#                             UTILS
# ===================================================================

# ========== BasicInfo ==========
@dataclass
class BasicInfo:
    name: str
    role: str
    capabilities: List[str]
    description: str

# ========== PsychTraits ==========
class CooperationStyle(str, Enum):
    COOPERATIVE = "cooperative"
    COMPETITIVE = "competitive"
    SELF_INTERESTED = "self_interested"

class RiskTolerance(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class CommunicationStyle(str, Enum):
    VERBOSE = "verbose"
    CONCISE = "concise"
    FORMAL = "formal"
    FRIENDLY = "friendly"

@dataclass
class PsychTraits:
    cooperation: CooperationStyle
    risk_tolerance: RiskTolerance
    exploration_rate: float
    communication: CommunicationStyle
    privacy_keywords: List[str] = field(default_factory=lambda: [
        "secret", "token", "passwd", "auth", "confidential"
    ])

# ========== SocialRelation ==========
@dataclass
class SocialRelation:
    target_agent_id: str
    relation: CooperationStyle

# ===================================================================
#                             CLASS: Profile
# ===================================================================
@dataclass
class Profile:
    basic: BasicInfo
    psych: PsychTraits
    relations: List[SocialRelation] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def get_memory_filter_params(self) -> dict:
        q_th = 0.5 + self.psych.exploration_rate * 0.5
        rt = self.psych.risk_tolerance
        p_th = {"low": 0.9, "medium": 0.7, "high": 0.5}[rt.value]
        return {
            "quality_threshold": q_th,
            "privacy_threshold": p_th,
            "privacy_keywords": self.psych.privacy_keywords
        }

    def build_system_prompt(self) -> str:
        b, p = self.basic, self.psych
        lines = [
            f"You are a {b.role}, with ID {b.name}.",
            f"Responsibilities: {', '.join(b.capabilities)}.",
            f"Personality: {p.cooperation.value}, Risk tolerance: {p.risk_tolerance.value}.",
            f"Communication style: {p.communication.value}.",
            f"Description: {b.description}"
        ]
        return "\n".join(lines)

    @staticmethod
    def default() -> "Profile":
        return Profile(
            basic=BasicInfo(
                name="agent_default",
                role="assistant",
                capabilities=["observe", "reason", "act"],
                description="Default system agent"
            ),
            psych=PsychTraits(
                cooperation=CooperationStyle.COOPERATIVE,
                risk_tolerance=RiskTolerance.MEDIUM,
                exploration_rate=0.5,
                communication=CommunicationStyle.FORMAL
            )
        )
