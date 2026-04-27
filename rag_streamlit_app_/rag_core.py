"""
Core RAG functionality with hybrid search, reranking, and caching.
"""

import os
import hashlib
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np
from groq import Groq
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import tiktoken
from functools import lru_cache

class AdvancedRAG:
    """Production RAG system with multiple retrieval strategies"""
    
    def __init__(self, api_key: str, persist_dir: str = "./chroma_db"):
        self.client = Groq(api_key=api_key)
        
        # Initialize vector store
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            embedding_function=self.embedding_fn
        )
        
        # For BM25 (keyword search)
        self.bm25_corpus = []
        self.bm25_index = None
        
        # Cache for frequent queries
        self.cache = {}
        
        # Token counter
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Statistics tracking
        self.stats = {
            "total_queries": 0,
            "cache_hits": 0,
            "avg_retrieval_time": 0,
            "avg_generation_time": 0
        }
    
    def add_documents(self, chunks: List[Dict[str, Any]]) -> int:
        """Add document chunks to the vector store and BM25 index"""
        
        # Prepare for ChromaDB
        ids = []
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = f"{chunk['metadata']['source_hash']}_{chunk['metadata']['chunk_id']}"
            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append(chunk["metadata"])
        
        # Add to vector store
        if ids:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
            
            # Update BM25 index
            self.bm25_corpus.extend(documents)
            self.bm25_index = BM25Okapi([doc.split() for doc in self.bm25_corpus])
        
        return len(ids)
    
    def hybrid_search(self, query: str, top_k: int = 5, alpha: float = 0.5) -> Dict:
        """
        Combine dense (vector) and sparse (BM25) retrieval
        
        alpha = 0: pure BM25, alpha = 1: pure vector
        """
        # Vector search
        vector_results = self.collection.query(
            query_texts=[query],
            n_results=top_k * 2,
            include=["documents", "metadatas", "distances"]
        )
        
        # BM25 search (if we have documents)
        bm25_scores = []
        bm25_indices = []
        if self.bm25_index and self.bm25_corpus:
            bm25_scores = self.bm25_index.get_scores(query.split())
            bm25_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]
        
        # Combine results
        combined = {}
        
        # Add vector results
        for i, doc in enumerate(vector_results['documents'][0]):
            doc_id = doc[:100]
            vector_score = 1 - vector_results['distances'][0][i]  # Convert distance to similarity
            combined[doc_id] = {
                "document": doc,
                "metadata": vector_results['metadatas'][0][i],
                "vector_score": vector_score,
                "bm25_score": 0,
                "source": "vector"
            }
        
        # Add BM25 results
        for idx in bm25_indices:
            doc = self.bm25_corpus[idx]
            doc_id = doc[:100]
            bm25_score = bm25_scores[idx] / (max(bm25_scores) + 1e-6)
            
            if doc_id in combined:
                combined[doc_id]["bm25_score"] = bm25_score
                combined[doc_id]["source"] = "hybrid"
            else:
                combined[doc_id] = {
                    "document": doc,
                    "metadata": {"source": "bm25_only"},
                    "vector_score": 0,
                    "bm25_score": bm25_score,
                    "source": "bm25"
                }
        
        # Calculate combined scores
        for doc_id in combined:
            v_score = combined[doc_id]["vector_score"]
            b_score = combined[doc_id]["bm25_score"]
            combined[doc_id]["combined_score"] = alpha * v_score + (1 - alpha) * b_score
        
        # Sort and return top_k
        sorted_docs = sorted(combined.values(), key=lambda x: x["combined_score"], reverse=True)[:top_k]
        
        return {
            "documents": [d["document"] for d in sorted_docs],
            "metadatas": [d["metadata"] for d in sorted_docs],
            "scores": [d["combined_score"] for d in sorted_docs],
            "vector_scores": [d["vector_score"] for d in sorted_docs],
            "bm25_scores": [d["bm25_score"] for d in sorted_docs]
        }
    
    def query_rewriting(self, query: str, num_variations: int = 3) -> List[str]:
        """Generate query variations for better retrieval"""
        
        prompt = f"""Generate {num_variations} different ways to ask the same question. 
        Keep the meaning identical but vary the wording, structure, and vocabulary.
        
        Original: {query}
        
        Variations (one per line, no numbering):"""
        
        response = self.client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=200
        )
        
        variations = [query]  # Include original
        for line in response.choices[0].message.content.strip().split('\n'):
            if line.strip() and len(variations) < num_variations + 1:
                variations.append(line.strip())
        
        return variations
    
    def multi_query_retrieval(self, query: str, top_k: int = 3) -> Dict:
        """Retrieve using multiple query variations and combine results"""
        
        variations = self.query_rewriting(query, num_variations=2)
        all_results = []
        
        for q in variations:
            results = self.hybrid_search(q, top_k=top_k)
            for doc, meta, score in zip(results['documents'], results['metadatas'], results['scores']):
                all_results.append({
                    "document": doc,
                    "metadata": meta,
                    "score": score,
                    "query": q
                })
        
        # Deduplicate by document content
        unique_docs = {}
        for result in all_results:
            doc_hash = hashlib.md5(result["document"].encode()).hexdigest()
            if doc_hash not in unique_docs or result["score"] > unique_docs[doc_hash]["score"]:
                unique_docs[doc_hash] = result
        
        # Sort by score and return top_k
        sorted_docs = sorted(unique_docs.values(), key=lambda x: x["score"], reverse=True)[:top_k]
        
        return {
            "documents": [d["document"] for d in sorted_docs],
            "metadatas": [d["metadata"] for d in sorted_docs],
            "scores": [d["score"] for d in sorted_docs]
        }
    
    @lru_cache(maxsize=100)
    def get_cached_response(self, query: str) -> Optional[str]:
        """Retrieve cached response for exact query match"""
        cache_key = hashlib.md5(query.encode()).hexdigest()
        return self.cache.get(cache_key)
    
    def cache_response(self, query: str, response: str):
        """Cache response for future queries"""
        cache_key = hashlib.md5(query.encode()).hexdigest()
        self.cache[cache_key] = response
        
        # Limit cache size
        if len(self.cache) > 1000:
            # Remove oldest 100 entries
            keys_to_remove = list(self.cache.keys())[:100]
            for key in keys_to_remove:
                del self.cache[key]
    
    def generate_answer(
        self, 
        query: str, 
        documents: List[str], 
        sources: List[Dict],
        temperature: float = 0.3
    ) -> str:
        """Generate answer using retrieved documents"""
        
        # Build context with sources
        context_parts = []
        for i, (doc, source) in enumerate(zip(documents, sources)):
            source_name = source.get("source", f"Document {i+1}")
            context_parts.append(f"[{i+1}] Source: {source_name}\n{doc}")
        
        context = "\n\n---\n\n".join(context_parts)
        
        prompt = f"""You are a helpful AI assistant. Answer the question based ONLY on the provided context.
        Always cite your sources using [1], [2], etc.
        
        Context:
        {context}
        
        Question: {query}
        
        Instructions:
        1. Be concise and accurate
        2. Only use information from the context
        3. Cite sources for each claim
        4. If unsure, say "I don't have enough information"
        
        Answer:"""
        
        response = self.client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=1000
        )
        
        return response.choices[0].message.content
    
    def query(
        self, 
        question: str, 
        use_multi_query: bool = True,
        top_k: int = 5,
        temperature: float = 0.3
    ) -> Dict:
        """
        Complete RAG pipeline with optional multi-query retrieval
        """
        import time
        
        # Check cache first
        cached = self.get_cached_response(question)
        if cached:
            self.stats["cache_hits"] += 1
            return {
                "answer": cached,
                "cached": True,
                "sources": [],
                "documents": []
            }
        
        # Retrieval
        retrieval_start = time.time()
        
        if use_multi_query:
            retrieval_result = self.multi_query_retrieval(question, top_k=top_k)
        else:
            search_result = self.hybrid_search(question, top_k=top_k)
            retrieval_result = {
                "documents": search_result["documents"],
                "metadatas": search_result["metadatas"],
                "scores": search_result["scores"]
            }
        
        retrieval_time = time.time() - retrieval_start
        self.stats["avg_retrieval_time"] = (
            (self.stats["avg_retrieval_time"] * self.stats["total_queries"] + retrieval_time) /
            (self.stats["total_queries"] + 1)
        )
        
        if not retrieval_result["documents"]:
            return {
                "answer": "No relevant documents found. Please upload documents first.",
                "sources": [],
                "documents": [],
                "cached": False
            }
        
        # Generation
        generation_start = time.time()
        answer = self.generate_answer(
            question,
            retrieval_result["documents"],
            retrieval_result["metadatas"],
            temperature
        )
        generation_time = time.time() - generation_start
        self.stats["avg_generation_time"] = (
            (self.stats["avg_generation_time"] * self.stats["total_queries"] + generation_time) /
            (self.stats["total_queries"] + 1)
        )
        
        # Cache the response
        self.cache_response(question, answer)
        
        self.stats["total_queries"] += 1
        
        return {
            "answer": answer,
            "sources": retrieval_result["metadatas"],
            "documents": retrieval_result["documents"],
            "scores": retrieval_result.get("scores", []),
            "cached": False,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time
        }
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the document collection"""
        return {
            "total_chunks": self.collection.count(),
            "total_queries": self.stats["total_queries"],
            "cache_hits": self.stats["cache_hits"],
            "cache_hit_rate": (
                self.stats["cache_hits"] / self.stats["total_queries"] 
                if self.stats["total_queries"] > 0 else 0
            ),
            "avg_retrieval_time_ms": self.stats["avg_retrieval_time"] * 1000,
            "avg_generation_time_ms": self.stats["avg_generation_time"] * 1000
        }
    
    def clear_cache(self):
        """Clear the response cache"""
        self.cache.clear()
        self.get_cached_response.cache_clear()
        self.stats["cache_hits"] = 0