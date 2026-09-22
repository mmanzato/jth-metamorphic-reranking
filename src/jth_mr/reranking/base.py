"""Abstract re-ranking strategy interface (Phase 27).

Only `ListwiseReRanker` is functional initially. `PointwiseReRanker` and
`PairwiseReRanker` are future extension points implementing the same interface --
evaluation, metrics, and statistics code depends only on this interface's output
(`RerankResult`), never on which strategy produced it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingResponse
from jth_mr.metamorphic.base import CanonicalRequest, PresentationSpec
from jth_mr.prompts.templates import PromptTemplates


@dataclass
class RerankResult:
    request_id: str
    strategy: str
    ranked_job_ids: list[str]  # most suitable first; [] if the call failed validation
    status: str  # mirrors RankingResponse.status: "ok" | "error" | "invalid_ranking"
    response: RankingResponse
    tag_to_job_id: dict[str, str] = field(default_factory=dict)


class ReRanker(ABC):
    strategy: str

    @abstractmethod
    def rerank(
        self,
        request_id: str,
        request: CanonicalRequest,
        spec: PresentationSpec,
        provider: LLMProvider,
        model_config: ModelConfig,
        templates: PromptTemplates,
    ) -> RerankResult:
        ...
