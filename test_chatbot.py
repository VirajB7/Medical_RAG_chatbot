#!/usr/bin/env python3
"""
Test script for Medical RAG Chatbot
Run with: python test_chatbot.py
"""

import os
import json
import time
import unittest
from typing import List, Dict
from main import MedicalRAGChatbot, create_sample_data

class TestMedicalRAGChatbot(unittest.TestCase):
    """Test cases for Medical RAG Chatbot"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures before all test methods"""
        print("🔧 Setting up test environment...")
        
        # Check for API key
        cls.api_key = os.getenv('OPENAI_API_KEY')
        if not cls.api_key:
            print("❌ OPENAI_API_KEY not found in environment variables")
            print("⚠️  Some tests will be skipped")
            cls.skip_llm_tests = True
        else:
            cls.skip_llm_tests = False
        
        # Create sample data
        cls.data_file = create_sample_data()
        print(f"✅ Created sample data: {cls.data_file}")
        
        # Initialize chatbot if API key is available
        if not cls.skip_llm_tests:
            cls.chatbot = MedicalRAGChatbot(cls.api_key)
            cls.chatbot.setup_knowledge_base(cls.data_file)
            print("✅ Chatbot initialized and knowledge base set up")
    
    def test_data_loading(self):
        """Test data loading functionality"""
        print("\n🧪 Testing data loading...")
        
        if self.skip_llm_tests:
            chatbot = MedicalRAGChatbot("dummy_key")
        else:
            chatbot = self.chatbot
        
        # Test CSV loading
        df = chatbot.load_medical_data(self.data_file)
        self.assertIsNotNone(df)
        self.assertGreater(len(df), 0)
        self.assertIn('question', df.columns)
        self.assertIn('answer', df.columns)
        print("✅ Data loading test passed")
    
    def test_document_preprocessing(self):
        """Test document preprocessing"""
        print("\n🧪 Testing document preprocessing...")
        
        if self.skip_llm_tests:
            chatbot = MedicalRAGChatbot("dummy_key")
        else:
            chatbot = self.chatbot
        
        df = chatbot.load_medical_data(self.data_file)
        documents = chatbot.preprocess_documents(df)
        
        self.assertIsNotNone(documents)
        self.assertGreater(len(documents), 0)
        self.assertEqual(len(documents), len(df))
        
        # Check document format
        for doc in documents:
            self.assertIn("Question:", doc)
            self.assertIn("Answer:", doc)
        
        print("✅ Document preprocessing test passed")
    
    def test_embeddings_creation(self):
        """Test embedding creation"""
        print("\n🧪 Testing embeddings creation...")
        
        if self.skip_llm_tests:
            chatbot = MedicalRAGChatbot("dummy_key")
        else:
            chatbot = self.chatbot
        
        df = chatbot.load_medical_data(self.data_file)
        documents = chatbot.preprocess_documents(df)
        embeddings = chatbot.create_embeddings(documents)
        
        self.assertIsNotNone(embeddings)
        self.assertEqual(embeddings.shape[0], len(documents))
        self.assertEqual(embeddings.shape[1], chatbot.embedding_dim)
        print("✅ Embeddings creation test passed")
    
    def test_faiss_index(self):
        """Test FAISS index building"""
        print("\n🧪 Testing FAISS index...")
        
        if self.skip_llm_tests:
            chatbot = MedicalRAGChatbot("dummy_key")
        else:
            chatbot = self.chatbot
        
        df = chatbot.load_medical_data(self.data_file)
        documents = chatbot.preprocess_documents(df)
        embeddings = chatbot.create_embeddings(documents)
        chatbot.build_index(embeddings)
        
        self.assertIsNotNone(chatbot.index)
        self.assertEqual(chatbot.index.ntotal, len(documents))
        print("✅ FAISS index test passed")
    
    def test_document_retrieval(self):
        """Test document retrieval"""
        print("\n🧪 Testing document retrieval...")
        
        if self.skip_llm_tests:
            chatbot = MedicalRAGChatbot("dummy_key")
            chatbot.setup_knowledge_base(self.data_file)
        else:
            chatbot = self.chatbot
        
        # Test retrieval
        query = "diabetes symptoms"
        results = chatbot.retrieve_relevant_documents(query, top_k=3)
        
        self.assertIsNotNone(results)
        self.assertGreater(len(results), 0)
        self.assertLessEqual(len(results), 3)
        
        # Check result structure
        for result in results:
            self.assertIn('question', result)
            self.assertIn('answer', result)
            self.assertIn('similarity_score', result)
            self.assertIn('rank', result)
        
        print("✅ Document retrieval test passed")
    
    @unittest.skipIf(os.getenv('OPENAI_API_KEY') is None, "OpenAI API key not available")
    def test_answer_generation(self):
        """Test answer generation with OpenAI"""
        print("\n🧪 Testing answer generation...")
        
        query = "What are the symptoms of diabetes?"
        retrieved_docs = self.chatbot.retrieve_relevant_documents(query, top_k=2)
        answer = self.chatbot.generate_answer(query, retrieved_docs)
        
        self.assertIsNotNone(answer)
        self.assertGreater(len(answer), 0)
        self.assertIsInstance(answer, str)
        print("✅ Answer generation test passed")
    
    @unittest.skipIf(os.getenv('OPENAI_API_KEY') is None, "OpenAI API key not available")
    def test_end_to_end_chat(self):
        """Test end-to-end chat functionality"""
        print("\n🧪 Testing end-to-end chat...")
        
        test_queries = [
            "What are the symptoms of diabetes?",
            "Can children take paracetamol?",
            "What foods are good for heart health?"
        ]
        
        for query in test_queries:
            print(f"   Testing query: {query}")
            response = self.chatbot.chat(query)
            
            self.assertIsNotNone(response)
            self.assertIn('answer', response)
            self.assertIn('query', response)
            self.assertIn('retrieved_documents', response)
            self.assertIn('timestamp', response)
            
            # Check answer quality
            self.assertGreater(len(response['answer']), 10)
            
        print("✅ End-to-end chat test passed")

def run_performance_tests():
    """Run performance benchmarks"""
    print("\n⚡ Running performance tests...")
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("⚠️  Skipping performance tests - no API key")
        return
    
    chatbot = MedicalRAGChatbot(api_key)
    chatbot.setup_knowledge_base(create_sample_data())
    
    test_queries = [
        "diabetes symptoms",
        "heart health foods", 
        "child medication safety",
        "blood pressure symptoms",
        "daily water intake"
    ]
    
    times = []
    
    for query in test_queries:
        start_time = time.time()
        response = chatbot.chat(query)
        end_time = time.time()
        
        response_time = end_time - start_time
        times.append(response_time)
        
        print(f"   Query: '{query}' - {response_time:.2f}s")
    
    avg_time = sum(times) / len(times)
    print(f"📊 Average response time: {avg_time:.2f}s")
    
    if avg_time < 10:
        print("✅ Performance: GOOD")
    elif avg_time < 20:
        print("⚠️  Performance: ACCEPTABLE")
    else:
        print("❌ Performance: NEEDS IMPROVEMENT")

def run_quality_tests():
    """Run response quality tests"""
    print("\n📝 Running response quality tests...")
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("⚠️  Skipping quality tests - no API key")
        return
    
    chatbot = MedicalRAGChatbot(api_key)
    chatbot.setup_knowledge_base(create_sample_data())
    
    # Test cases with expected keywords
    test_cases = [
        {
            "query": "What are early symptoms of diabetes?",
            "expected_keywords": ["thirst", "urination", "weight", "hunger", "vision"]
        },
        {
            "query": "Can children take paracetamol?",
            "expected_keywords": ["children", "age", "dose", "doctor", "professional"]
        },
        {
            "query": "Heart healthy foods",
            "expected_keywords": ["fish", "vegetables", "whole grains", "heart", "healthy"]
        }
    ]
    
    quality_scores = []
    
    for test_case in test_cases:
        query = test_case["query"]
        expected = test_case["expected_keywords"]
        
        response = chatbot.chat(query)
        answer = response['answer'].lower()
        
        # Calculate keyword match score
        matches = sum(1 for keyword in expected if keyword.lower() in answer)
        score = matches / len(expected)
        quality_scores.append(score)
        
        print(f"   Query: '{query}'")
        print(f"   Keyword match: {matches}/{len(expected)} ({score:.1%})")
    
    avg_quality = sum(quality_scores) / len(quality_scores)
    print(f"📊 Average quality score: {avg_quality:.1%}")
    
    if avg_quality >= 0.7:
        print("✅ Quality: GOOD")
    elif avg_quality >= 0.5:
        print("⚠️  Quality: ACCEPTABLE")
    else:
        print("❌ Quality: NEEDS IMPROVEMENT")

def main():
    """Main test function"""
    print("🧪 Medical RAG Chatbot Test Suite")
    print("=" * 50)
    
    # Run unit tests
    print("\n1️⃣  Running Unit Tests...")
    unittest.main(argv=[''], exit=False, verbosity=0)
    
    # Run performance tests
    print("\n2️⃣  Running Performance Tests...")
    run_performance_tests()
    
    # Run quality tests
    print("\n3️⃣  Running Quality Tests...")
    run_quality_tests()
    
    print("\n✅ Test suite completed!")
    print("\n💡 Tips for improvement:")
    print("   • Use larger, more diverse medical FAQ datasets")
    print("   • Fine-tune embedding models for medical domain")
    print("   • Implement caching for better performance")
    print("   • Add conversation memory for follow-up questions")

if __name__ == "__main__":
    main()