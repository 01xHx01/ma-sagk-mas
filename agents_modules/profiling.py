from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List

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
class BasicInfo:
    name: str
    role: str
    capabilities: List[str]
    description: str

@dataclass
class PsychTraits:
    cooperation: CooperationStyle
    risk_tolerance: RiskTolerance
    exploration_rate: float
    communication: CommunicationStyle

@dataclass
class SocialRelation:
    target_agent_id: str
    relation: CooperationStyle

@dataclass
class Profile:
    basic: BasicInfo
    psych: PsychTraits
    relations: List[SocialRelation] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

class PromptBuilder:
    @staticmethod
    def build_system_prompt(profile: Profile) -> str:
        b, p = profile.basic, profile.psych
        lines = [
            f"You are a {b.role}, with ID {b.name}.",
            f"Responsibilities: {', '.join(b.capabilities)}.",
            f"Personality: {p.cooperation.value}, Risk tolerance: {p.risk_tolerance.value}.",
            f"Communication style: {p.communication.value}.",
            f"Description: {b.description}"
        ]
        return "\n".join(lines)
# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----     