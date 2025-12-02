"""
Test 2: Retrieval Quality Assessment
Measures if correct document chunks are retrieved for answering questions
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import json
from datetime import datetime

load_dotenv()

def test_retrieval_quality(pdf_path: str, pdf_name: str):
    """
    Test if retrieved chunks actually contain information needed to answer questions
    """
    print("\n" + "="*80)
    print(f"📄 TESTING RETRIEVAL: {pdf_name}")
    print("="*80)
    
    # Load and process PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)
    
    print(f"✓ Created {len(texts)} chunks")
    
    # Create vector store
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(texts, embeddings)
    
    # Test queries with expected keywords
    test_queries = [
        {
            "query": "Who are the people involved?",
            "expected_keywords": ["name", "person", "party", "individual"],
            "must_contain": 1  # At least 1 keyword
        },
        {
            "query": "What monetary amounts are mentioned?",
            "expected_keywords": ["₹", "rupees", "rs", "amount", "cost", "price"],
            "must_contain": 1
        },
        {
            "query": "What dates are mentioned?",
            "expected_keywords": ["2025", "2024", "2023", "date", "day", "month"],
            "must_contain": 1
        },
        {
            "query": "What is the main event described?",
            "expected_keywords": ["incident", "event", "occurred", "happened", "reported"],
            "must_contain": 1
        },
        {
            "query": "Where did this take place?",
            "expected_keywords": ["address", "location", "place", "court", "drive", "road"],
            "must_contain": 1
        }
    ]
    
    results = []
    total_precision = 0
    
    for test in test_queries:
        query = test["query"]
        expected = test["expected_keywords"]
        must_contain = test["must_contain"]
        
        print(f"\n{'─'*80}")
        print(f"🔍 Query: {query}")
        
        # Retrieve top k chunks
        retrieved_docs = vector_store.similarity_search(query, k=5)
        
        # Check if expected keywords in retrieved chunks
        retrieved_text = " ".join([doc.page_content for doc in retrieved_docs]).lower()
        
        matches = [kw for kw in expected if kw.lower() in retrieved_text]
        match_count = len(matches)
        
        # Calculate precision
        precision = (match_count / len(expected)) * 100
        relevant = "✅ RELEVANT" if match_count >= must_contain else "❌ INSUFFICIENT"
        
        print(f"   Retrieved: {len(retrieved_docs)} chunks")
        print(f"   Keywords Found: {match_count}/{len(expected)} - {relevant}")
        if matches:
            print(f"   Matched: {', '.join(matches)}")
        print(f"   Precision: {precision:.1f}%")
        
        # Show snippet of best chunk
        if retrieved_docs:
            best_chunk = retrieved_docs[0].page_content[:150]
            print(f"   Best Match: \"{best_chunk}...\"")
        
        total_precision += precision
        
        results.append({
            "query": query,
            "precision": precision,
            "matches": matches,
            "relevant": match_count >= must_contain
        })
    
    avg_precision = total_precision / len(test_queries)
    
    return {
        "pdf_name": pdf_name,
        "avg_precision": avg_precision,
        "queries": results,
        "total_chunks": len(texts)
    }

def run_retrieval_quality_test(num_pdfs: int = 5):
    """Run retrieval quality test on multiple PDFs"""
    print("\n" + "="*80)
    print("    RETRIEVAL QUALITY TEST - Chunk Relevance Assessment")
    print("="*80 + "\n")
    
    uploads_dir = "uploads"
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    import random
    selected_pdfs = random.sample(pdf_files, min(num_pdfs, len(pdf_files)))
    
    all_results = []
    
    for pdf_file in selected_pdfs:
        pdf_path = os.path.join(uploads_dir, pdf_file)
        result = test_retrieval_quality(pdf_path, pdf_file)
        all_results.append(result)
        
        print(f"\n📊 Average Precision: {result['avg_precision']:.2f}%")
    
    # Final Report
    print("\n\n" + "="*80)
    print("📊 RETRIEVAL QUALITY FINAL REPORT")
    print("="*80 + "\n")
    
    overall_precision = sum(r['avg_precision'] for r in all_results) / len(all_results)
    
    print(f"📄 PDFs Tested: {len(all_results)}")
    print(f"🔍 Queries per PDF: 5")
    print(f"\n🎯 OVERALL RETRIEVAL PRECISION: {overall_precision:.2f}%\n")
    
    if overall_precision >= 80:
        print("🌟 EXCELLENT: Retrieval system is highly accurate")
    elif overall_precision >= 65:
        print("✅ GOOD: Retrieval works well for most queries")
    elif overall_precision >= 50:
        print("⚠️ FAIR: Retrieval needs improvement")
    else:
        print("❌ POOR: Consider adjusting chunk size or embeddings")
    
    # Save report
    report = {
        "test_date": datetime.now().isoformat(),
        "summary": {
            "pdfs_tested": len(all_results),
            "overall_precision": round(overall_precision, 2)
        },
        "detailed_results": all_results
    }
    
    with open("retrieval_quality_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Report saved to: retrieval_quality_report.json")
    print("\n" + "="*80 + "\n")
    
    return overall_precision

if __name__ == "__main__":
    run_retrieval_quality_test(num_pdfs=5)
