from typing import List, Dict, Any
import re
from collections import Counter

class EvaluationFramework:
    def __init__(self):
        self.evaluation_results = []

    def calculate_answer_relevance(self, generated_answer: str, reference_answer: str = None) -> float:
        if not generated_answer:
            return 0.0
        
        words = re.findall(r'\w+', generated_answer.lower())
        if not words:
            return 0.0
        
        word_count = len(words)
        unique_words = len(set(words))
        
        diversity_score = unique_words / word_count if word_count > 0 else 0.0
        length_score = min(len(generated_answer) / 500, 1.0)
        
        return (diversity_score * 0.4 + length_score * 0.6)

    def calculate_context_relevance(self, retrieved_docs: List[str], query: str) -> float:
        if not retrieved_docs:
            return 0.0
        
        query_words = set(re.findall(r'\w+', query.lower()))
        scores = []
        
        for doc in retrieved_docs:
            doc_words = set(re.findall(r'\w+', doc.lower()))
            if query_words:
                overlap = len(query_words & doc_words) / len(query_words)
                scores.append(overlap)
        
        return sum(scores) / len(scores) if scores else 0.0

    def calculate_source_diversity(self, retrieved_docs: List[str]) -> float:
        if not retrieved_docs:
            return 0.0
        
        return min(len(retrieved_docs) / 5, 1.0)

    def evaluate_response(self, query: str, answer: str, retrieved_docs: List[str], 
                        reference_answer: str = None) -> Dict[str, Any]:
        metrics = {
            "answer_relevance": self.calculate_answer_relevance(answer, reference_answer),
            "context_relevance": self.calculate_context_relevance(retrieved_docs, query),
            "source_diversity": self.calculate_source_diversity(retrieved_docs),
            "answer_length": len(answer),
            "num_sources": len(retrieved_docs)
        }
        
        metrics["overall_score"] = (
            metrics["answer_relevance"] * 0.4 +
            metrics["context_relevance"] * 0.4 +
            metrics["source_diversity"] * 0.2
        )
        
        self.evaluation_results.append({
            "query": query,
            "answer": answer,
            "metrics": metrics
        })
        
        return metrics

    def get_evaluation_summary(self) -> Dict[str, Any]:
        if not self.evaluation_results:
            return {"message": "No evaluations performed yet"}
        
        total_scores = [r["metrics"]["overall_score"] for r in self.evaluation_results]
        
        return {
            "total_evaluations": len(self.evaluation_results),
            "average_score": sum(total_scores) / len(total_scores),
            "min_score": min(total_scores),
            "max_score": max(total_scores),
            "avg_answer_length": sum(r["metrics"]["answer_length"] for r in self.evaluation_results) / len(self.evaluation_results)
        }

    def reset(self):
        self.evaluation_results = []