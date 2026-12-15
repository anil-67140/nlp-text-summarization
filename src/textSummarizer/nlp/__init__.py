"""Optional, failure-isolated NLP features (keywords, entities, sentiment, language, readability, ...).

Every feature is heuristic or classical-ML based and runs offline; results carry a ``method`` label.
"""
from textSummarizer.nlp.classify import Category, categorize
from textSummarizer.nlp.entities import Entity, extract_entities
from textSummarizer.nlp.insights import document_insights
from textSummarizer.nlp.keywords import Keyword, extract_keyphrases, extract_keywords
from textSummarizer.nlp.language import LanguageResult, detect_language
from textSummarizer.nlp.questions import GeneratedQuestion, generate_questions
from textSummarizer.nlp.readability import readability_scores
from textSummarizer.nlp.sentiment import SentimentResult, analyze_sentiment
from textSummarizer.nlp.similarity import pairwise_similarity, semantic_similarity
from textSummarizer.nlp.topics import Topic, topic_model

__all__ = [
    "Category", "Entity", "GeneratedQuestion", "Keyword", "LanguageResult", "SentimentResult", "Topic",
    "analyze_sentiment", "categorize", "detect_language", "document_insights", "extract_entities",
    "extract_keyphrases", "extract_keywords", "generate_questions", "pairwise_similarity",
    "readability_scores", "semantic_similarity", "topic_model",
]
