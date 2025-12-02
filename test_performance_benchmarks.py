"""
Test 5: Performance Benchmarking
Measures response times, cache optimization, and system performance
"""

import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import json
from datetime import datetime
import statistics

load_dotenv()

def create_qa_chain(vector_store):
    """Create simple QA chain"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 8})
    
    template = """Answer based on context:

Context: {context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])
    
    chain = {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    } | prompt | llm | StrOutputParser()
    
    return chain

def measure_qa_performance(pdf_path: str, pdf_name: str, num_questions: int = 5):
    """Measure Q&A performance for a single PDF"""
    print(f"\n📄 Testing: {pdf_name}")
    
    # Measure document loading time
    start = time.time()
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    load_time = time.time() - start
    
    # Measure vector store creation
    start = time.time()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(texts, embeddings)
    vectorization_time = time.time() - start
    
    # Create QA chain
    qa_chain = create_qa_chain(vector_store)
    
    questions = [
        "What is this document about?",
        "Who are the main parties involved?",
        "What are the key dates mentioned?",
        "What monetary amounts are specified?",
        "What is the main conclusion or decision?"
    ][:num_questions]
    
    query_times = []
    
    for question in questions:
        start = time.time()
        response = qa_chain.invoke(question)
        query_time = time.time() - start
        query_times.append(query_time)
    
    return {
        "pdf_name": pdf_name,
        "load_time": load_time,
        "vectorization_time": vectorization_time,
        "avg_query_time": statistics.mean(query_times),
        "min_query_time": min(query_times),
        "max_query_time": max(query_times),
        "total_time": load_time + vectorization_time + sum(query_times),
        "num_chunks": len(texts)
    }

def measure_cache_performance():
    """Measure cache hit performance vs fresh query"""
    print("\n" + "="*80)
    print("⚡ TESTING CACHE OPTIMIZATION")
    print("="*80)
    
    uploads_dir = "uploads"
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    if not pdf_files:
        print("❌ No PDFs found")
        return None
    
    test_pdf = os.path.join(uploads_dir, pdf_files[0])
    
    # First query (cold start)
    print("\n🔷 Cold Start (No Cache):")
    start = time.time()
    loader = PyPDFLoader(test_pdf)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(texts, embeddings)
    
    qa_chain = create_qa_chain(vector_store)
    
    response = qa_chain.invoke("What is this document about?")
    cold_time = time.time() - start
    print(f"   Time: {cold_time:.2f}s")
    
    # Simulated cache hit (reusing vector store)
    print("\n[W] Warm Start (With Cache):")
    start = time.time()
    response = qa_chain.invoke("Who are the parties involved?")
    warm_time = time.time() - start
    print(f"   Time: {warm_time:.2f}s")
    
    speedup = ((cold_time - warm_time) / cold_time) * 100
    
    print(f"\n⚡ Cache Speedup: {speedup:.1f}%")
    print(f"   Cold: {cold_time:.2f}s → Warm: {warm_time:.2f}s")
    
    return {
        "cold_start_time": cold_time,
        "warm_start_time": warm_time,
        "speedup_percent": speedup
    }

def measure_scalability(num_pdfs_list: list = [1, 3, 5]):
    """Test how performance scales with multiple PDFs"""
    print("\n" + "="*80)
    print("📈 TESTING SCALABILITY")
    print("="*80)
    
    uploads_dir = "uploads"
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    results = []
    
    for num_pdfs in num_pdfs_list:
        if num_pdfs > len(pdf_files):
            continue
        
        print(f"\n📚 Testing with {num_pdfs} PDF(s):")
        
        import random
        selected = random.sample(pdf_files, num_pdfs)
        paths = [os.path.join(uploads_dir, f) for f in selected]
        
        start = time.time()
        
        # Load all PDFs
        all_docs = []
        for path in paths:
            loader = PyPDFLoader(path)
            all_docs.extend(loader.load())
        
        # Create unified vector store
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.split_documents(all_docs)
        embeddings = OpenAIEmbeddings()
        vector_store = FAISS.from_documents(texts, embeddings)
        
        # Query
        qa_chain = create_qa_chain(vector_store)
        
        response = qa_chain.invoke("What are the main topics?")
        
        total_time = time.time() - start
        
        print(f"   Total Chunks: {len(texts)}")
        print(f"   Processing Time: {total_time:.2f}s")
        
        results.append({
            "num_pdfs": num_pdfs,
            "total_chunks": len(texts),
            "processing_time": total_time
        })
    
    return results

def run_performance_benchmarks(num_pdfs: int = 5):
    """Run comprehensive performance benchmarks"""
    print("\n" + "="*80)
    print("    PERFORMANCE BENCHMARKING TEST")
    print("="*80 + "\n")
    
    uploads_dir = "uploads"
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    # Test 1: Individual PDF Performance
    print("\n" + "="*80)
    print("🔷 TEST 1: Individual PDF Performance")
    print("="*80)
    
    import random
    selected_pdfs = random.sample(pdf_files, min(num_pdfs, len(pdf_files)))
    
    pdf_results = []
    for pdf_file in selected_pdfs:
        pdf_path = os.path.join(uploads_dir, pdf_file)
        result = measure_qa_performance(pdf_path, pdf_file)
        pdf_results.append(result)
        
        print(f"   Load: {result['load_time']:.2f}s | Vector: {result['vectorization_time']:.2f}s | Query: {result['avg_query_time']:.2f}s")
    
    # Test 2: Cache Performance
    cache_result = measure_cache_performance()
    
    # Test 3: Scalability
    scalability_results = measure_scalability()
    
    # Final Report
    print("\n\n" + "="*80)
    print("📊 PERFORMANCE BENCHMARKS FINAL REPORT")
    print("="*80 + "\n")
    
    avg_load = statistics.mean([r['load_time'] for r in pdf_results])
    avg_vector = statistics.mean([r['vectorization_time'] for r in pdf_results])
    avg_query = statistics.mean([r['avg_query_time'] for r in pdf_results])
    
    print("🔷 Average Performance Metrics:")
    print(f"   Document Loading: {avg_load:.3f}s")
    print(f"   Vectorization: {avg_vector:.3f}s")
    print(f"   Query Response: {avg_query:.3f}s")
    print(f"   Total Pipeline: {(avg_load + avg_vector + avg_query):.3f}s")
    
    if cache_result:
        print(f"\n⚡ Cache Optimization:")
        print(f"   Speedup: {cache_result['speedup_percent']:.1f}%")
        print(f"   Cold Start: {cache_result['cold_start_time']:.2f}s")
        print(f"   Warm Start: {cache_result['warm_start_time']:.2f}s")
    
    print(f"\n📈 Scalability:")
    for scale in scalability_results:
        print(f"   {scale['num_pdfs']} PDF(s): {scale['processing_time']:.2f}s ({scale['total_chunks']} chunks)")
    
    # Performance Rating
    print("\n🎯 Overall Performance Rating:")
    if avg_query < 2.0:
        print("   🌟 EXCELLENT: Very fast response times")
    elif avg_query < 4.0:
        print("   ✅ GOOD: Acceptable performance")
    elif avg_query < 6.0:
        print("   ⚠️ FAIR: Could be optimized")
    else:
        print("   ❌ NEEDS IMPROVEMENT: Too slow")
    
    # Save report
    report = {
        "test_date": datetime.now().isoformat(),
        "summary": {
            "avg_load_time": round(avg_load, 3),
            "avg_vectorization_time": round(avg_vector, 3),
            "avg_query_time": round(avg_query, 3),
            "cache_speedup": round(cache_result['speedup_percent'], 2) if cache_result else 0
        },
        "pdf_results": pdf_results,
        "cache_result": cache_result,
        "scalability_results": scalability_results
    }
    
    with open("performance_benchmark_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Report saved to: performance_benchmark_report.json")
    print("\n" + "="*80 + "\n")
    
    return avg_query

if __name__ == "__main__":
    run_performance_benchmarks(num_pdfs=5)
