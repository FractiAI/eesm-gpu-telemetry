"""Epigenetic Execution-State Modeling for GPU telemetry."""

__all__ = [
    "EpigeneticPipeline",
    "stream_order_segments",
    "bounded_embedding",
    "markov_viterbi_decode",
    "condition_number",
]

def __getattr__(name: str):
    if name == "EpigeneticPipeline":
        from eesm.pipeline import EpigeneticPipeline
        return EpigeneticPipeline
    if name == "stream_order_segments":
        from eesm.stream import stream_order_segments
        return stream_order_segments
    if name == "bounded_embedding":
        from eesm.embedding import bounded_embedding
        return bounded_embedding
    if name == "markov_viterbi_decode":
        from eesm.markov import markov_viterbi_decode
        return markov_viterbi_decode
    if name == "condition_number":
        from eesm.covariance import condition_number
        return condition_number
    raise AttributeError(name)
