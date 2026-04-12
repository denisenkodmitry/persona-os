"""ML-backed extractor using sentence-transformers for clustering.

This extractor improves on the heuristic baseline by:
1. Embedding operator turns with a sentence-transformer model
2. Clustering similar turns (k-means or agglomerative)
3. Running heuristic inference per cluster
4. Merging with cross-cluster consensus for higher confidence

Requires: ``pip install "persona-os[ml]"`` (sentence-transformers).

If sentence-transformers is not installed, importing this module succeeds
but instantiating ``MLExtractor`` raises ``ImportError`` with a clear
message.
"""
from __future__ import annotations

from persona_os.extraction.extractor import (
    ExtractedTrait,
    ExtractionReport,
    Extractor,
    HeuristicExtractor,
    _avg,
    _evidence,
    _infer_assertiveness,
    _infer_empathy,
    _infer_formality,
    _infer_opening_pattern,
    _infer_question_habit,
    _infer_verbosity,
)
from persona_os.extraction.transcripts import Transcript, Turn


def _import_ml():
    """Lazy import of sentence-transformers; raises clear error if missing."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except ImportError:
        raise ImportError(
            "MLExtractor requires sentence-transformers. "
            'Install it with: pip install "persona-os[ml]"'
        ) from None


class MLExtractor(Extractor):
    """Embedding + clustering extractor for higher-quality trait inference.

    Falls back to ``HeuristicExtractor`` when the sample is too small for
    meaningful clustering (< 6 turns).
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        n_clusters: int | None = None,
        min_cluster_size: int = 3,
    ) -> None:
        SentenceTransformer = _import_ml()
        self._model = SentenceTransformer(model_name)
        self._n_clusters = n_clusters
        self._min_cluster_size = min_cluster_size
        self._heuristic = HeuristicExtractor()

    def extract(self, transcript: Transcript) -> ExtractionReport:
        op = transcript.operator_turns
        if len(op) < 6:
            # Too few turns for meaningful clustering — fall back
            return self._heuristic.extract(transcript)

        clusters = self._cluster_turns(op)
        return self._merge_clusters(transcript, op, clusters)

    def _cluster_turns(self, turns: list[Turn]) -> list[list[int]]:
        """Cluster turns by embedding similarity."""
        try:
            from sklearn.cluster import AgglomerativeClustering
        except ImportError:
            raise ImportError(
                "MLExtractor requires numpy and scikit-learn. "
                'Install them with: pip install "persona-os[ml]"'
            ) from None

        texts = [t.text for t in turns]
        embeddings = self._model.encode(texts)

        n_clusters = self._n_clusters or max(2, min(len(turns) // 4, 8))
        clustering = AgglomerativeClustering(n_clusters=n_clusters)
        labels = clustering.fit_predict(embeddings)

        clusters: dict[int, list[int]] = {}
        for i, label in enumerate(labels):
            clusters.setdefault(int(label), []).append(i)

        # Filter out clusters smaller than min_cluster_size
        return [
            indices for indices in clusters.values()
            if len(indices) >= self._min_cluster_size
        ]

    def _merge_clusters(
        self,
        transcript: Transcript,
        all_turns: list[Turn],
        clusters: list[list[int]],
    ) -> ExtractionReport:
        """Run heuristic inference per cluster and merge with consensus."""
        if not clusters:
            return self._heuristic.extract(transcript)

        # Gather per-cluster trait inferences
        cluster_verbosities: list[tuple[str, float]] = []
        cluster_formalities: list[tuple[str, float]] = []
        cluster_empathies: list[tuple[float, float]] = []
        cluster_assertiveness: list[tuple[float, float]] = []

        for indices in clusters:
            cluster_turns = [all_turns[i] for i in indices]

            v, cv, _ = _infer_verbosity(cluster_turns)
            cluster_verbosities.append((v, cv))

            f, cf, _ = _infer_formality(cluster_turns)
            cluster_formalities.append((f, cf))

            e, ce, _, _ = _infer_empathy(cluster_turns)
            cluster_empathies.append((e, ce))

            a, ca, _ = _infer_assertiveness(cluster_turns)
            cluster_assertiveness.append((a, ca))

        # Merge by confidence-weighted consensus
        traits: list[ExtractedTrait] = []

        # Verbosity: majority vote weighted by confidence
        verbosity = self._consensus_categorical(cluster_verbosities)
        traits.append(
            ExtractedTrait(
                dimension="style.verbosity",
                value=verbosity[0],
                confidence=min(0.95, verbosity[1] * 1.1),  # slight ML boost
                rationale=f"ML consensus from {len(clusters)} clusters",
                evidence=_evidence(all_turns, list(range(min(3, len(all_turns)))), transcript.source),
            )
        )

        formality = self._consensus_categorical(cluster_formalities)
        traits.append(
            ExtractedTrait(
                dimension="style.formality",
                value=formality[0],
                confidence=min(0.95, formality[1] * 1.1),
                rationale=f"ML consensus from {len(clusters)} clusters",
            )
        )

        empathy = self._consensus_numeric(cluster_empathies)
        emp_indices = [i for c in clusters for i in c[:1]]  # one per cluster
        traits.append(
            ExtractedTrait(
                dimension="emotional.empathy",
                value=round(empathy[0], 2),
                confidence=min(0.95, empathy[1] * 1.1),
                rationale=f"ML consensus from {len(clusters)} clusters",
                evidence=_evidence(all_turns, emp_indices, transcript.source),
            )
        )

        assertive = self._consensus_numeric(cluster_assertiveness)
        traits.append(
            ExtractedTrait(
                dimension="emotional.assertiveness",
                value=round(assertive[0], 2),
                confidence=min(0.95, assertive[1] * 1.1),
                rationale=f"ML consensus from {len(clusters)} clusters",
            )
        )

        # Opening and question habits use full turns (not clustered)
        has_opening, conf_o, op_idx = _infer_opening_pattern(all_turns)
        if has_opening:
            traits.append(
                ExtractedTrait(
                    dimension="rule.opening_acknowledgement",
                    value=True,
                    confidence=conf_o,
                    rationale="opens with greeting/acknowledgement consistently",
                    evidence=_evidence(all_turns, op_idx, transcript.source),
                )
            )

        asks_q, conf_q, why_q = _infer_question_habit(all_turns)
        if asks_q:
            traits.append(
                ExtractedTrait(
                    dimension="rule.clarifying_questions",
                    value=True,
                    confidence=conf_q,
                    rationale=why_q,
                )
            )

        spec = self._heuristic._build_persona(transcript, traits)
        suggested_tests = self._heuristic._suggest_tests(traits)

        notes = [
            f"ML extraction used {len(clusters)} clusters from {len(all_turns)} operator turns.",
            "Embedding model: " + self._model.get_sentence_embedding_dimension().__class__.__name__
            if hasattr(self._model, "get_sentence_embedding_dimension")
            else "ML-backed extraction",
        ]

        return ExtractionReport(
            operator_id=transcript.operator_id,
            sample_size=len(all_turns),
            traits=traits,
            suggested_persona=spec,
            suggested_tests=suggested_tests,
            notes=notes,
        )

    @staticmethod
    def _consensus_categorical(
        entries: list[tuple[str, float]],
    ) -> tuple[str, float]:
        """Confidence-weighted majority vote."""
        votes: dict[str, float] = {}
        for value, conf in entries:
            votes[value] = votes.get(value, 0.0) + conf
        if not votes:
            return "balanced", 0.0
        winner = max(votes, key=votes.get)  # type: ignore[arg-type]
        total = sum(votes.values())
        return winner, votes[winner] / total if total else 0.0

    @staticmethod
    def _consensus_numeric(
        entries: list[tuple[float, float]],
    ) -> tuple[float, float]:
        """Confidence-weighted average."""
        if not entries:
            return 0.5, 0.0
        total_conf = sum(c for _, c in entries)
        if total_conf == 0:
            return _avg([v for v, _ in entries]), 0.0
        weighted = sum(v * c for v, c in entries) / total_conf
        return weighted, total_conf / len(entries)
