# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List

# ===================================================================
# ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
# UTILS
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
# CLASS: Profile
# ===================================================================
@dataclass
class Profile:
    basic: BasicInfo
    psych: PsychTraits
    relations: List[SocialRelation] = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        logger.debug("Converted profile to dict: %s", d)
        return d

    def get_memory_filter_params(self) -> dict:
        q_th = 0.5 + self.psych.exploration_rate * 0.5
        rt = self.psych.risk_tolerance
        p_th = {"low": 0.9, "medium": 0.7, "high": 0.5}[rt.value]
        logger.info(
            "Memory filter params computed: quality_threshold=%.2f, privacy_threshold=%.2f, keywords=%s",
            q_th, p_th, self.psych.privacy_keywords
        )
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
        prompt = "\n".join(lines)
        logger.debug("System prompt built: %s", prompt.replace('\n', ' | '))
        return prompt

    def merge(self, other):
        """Merge another Profile into this Profile.

        Fields in 'other' will override current ones if they are not None.
        """
        if other.basic:
            if other.basic.name:
                logger.debug("Updating name: %s → %s", self.basic.name, other.basic.name)
                self.basic.name = other.basic.name
            if other.basic.role:
                logger.debug("Updating role: %s → %s", self.basic.role, other.basic.role)
                self.basic.role = other.basic.role
            if other.basic.capabilities:
                logger.debug("Updating capabilities: %s → %s", self.basic.capabilities, other.basic.capabilities)
                self.basic.capabilities = other.basic.capabilities
            if other.basic.description:
                logger.debug("Updating description.")

        if other.psych:
            if other.psych.cooperation:
                logger.debug("Updating cooperation: %s → %s", self.psych.cooperation, other.psych.cooperation)
                self.psych.cooperation = other.psych.cooperation
            if other.psych.risk_tolerance:
                logger.debug("Updating risk tolerance: %s → %s", self.psych.risk_tolerance, other.psych.risk_tolerance)
                self.psych.risk_tolerance = other.psych.risk_tolerance
            if other.psych.exploration_rate is not None:
                logger.debug("Updating exploration rate: %.2f → %.2f", self.psych.exploration_rate, other.psych.exploration_rate)
                self.psych.exploration_rate = other.psych.exploration_rate
            if other.psych.communication:
                logger.debug("Updating communication style: %s → %s", self.psych.communication, other.psych.communication)
                self.psych.communication = other.psych.communication
            if other.psych.privacy_keywords:
                logger.debug("Updating privacy keywords.")

        if other.relations:
            logger.debug("Replacing relations: %s → %s", self.relations, other.relations)
            self.relations = other.relations

    @staticmethod
    def default() -> "Profile":
        logger.info("Creating default profile")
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
