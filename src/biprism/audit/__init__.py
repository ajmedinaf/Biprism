"""Biprism Audit: which answers of a Spanish RAG assistant can be used without human review?

It needs no model weights. It takes answers with a correct/incorrect label and numeric signals,
fits a calibrated score on one part, and measures it on another part that it never saw.
"""
