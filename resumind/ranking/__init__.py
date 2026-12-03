"""Screening and ranking of resumes against a job description.

Owner: saif

Will contain: Sentence-BERT semantic similarity (bi-encoder), the
fine-tuned cross-encoder fit model (No / Potential / Good Fit), skill
overlap and experience matching, the learned scoring formula, the top-K
shortlist with explanations, and ranking metrics (P@K, NDCG@K, MRR).
"""
