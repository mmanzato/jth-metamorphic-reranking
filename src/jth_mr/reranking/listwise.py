"""Listwise re-ranking strategy (Phase 27): all N pool jobs are presented to the LLM in
a single request, and the model returns one ranking of all of them. This is the only
strategy implemented initially; pointwise/pairwise are future extension points against
the same `ReRanker` interface (reranking/base.py).
"""

from __future__ import annotations

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.metamorphic.base import CanonicalRequest, PresentationSpec
from jth_mr.prompts.builder import build_ranking_request
from jth_mr.prompts.templates import PromptTemplates
from jth_mr.reranking.base import ReRanker, RerankResult


class ListwiseReRanker(ReRanker):
    strategy = "listwise"

    def rerank(
        self,
        request_id: str,
        request: CanonicalRequest,
        spec: PresentationSpec,
        provider: LLMProvider,
        model_config: ModelConfig,
        templates: PromptTemplates,
    ) -> RerankResult:
        ranking_request, tag_to_job_id = build_ranking_request(request_id, request, spec, templates)
        response = provider.rank(ranking_request, model_config)

        if response.status == "ok":
            ranked_job_ids = [tag_to_job_id[tag] for tag in response.ranking]
        else:
            ranked_job_ids = []

        return RerankResult(
            request_id=request_id,
            strategy=self.strategy,
            ranked_job_ids=ranked_job_ids,
            status=response.status,
            response=response,
            tag_to_job_id=tag_to_job_id,
        )
