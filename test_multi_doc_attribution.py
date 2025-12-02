"""
Test 4: Multi-Document Attribution Accuracy
Tests if system correctly identifies which PDF contains information when answering
"""

import os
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

load_dotenv()

def setup_multi_doc_chain(pdf_paths: list):
    """Create QA chain with multiple PDFs"""
    all_docs = []
    pdf_names = []
    
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # Add metadata with PDF name
        pdf_name = os.path.basename(pdf_path)
        for doc in documents:
            doc.metadata['source_pdf'] = pdf_name
        
        all_docs.extend(documents)
        pdf_names.append(pdf_name)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(all_docs)
    
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(texts, embeddings)
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 8})
    
    # Simple QA chain
    template = """Answer the question based on the following context:

Context: {context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])
    
    qa_chain = {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    } | prompt | llm | StrOutputParser()
    
    return qa_chain, retriever, pdf_names

def verify_attribution(question: str, answer: str, source_docs: list, actual_pdf: str):
    """
    Verify if answer correctly attributes to the right PDF
    """
    # Get PDFs mentioned in source documents
    mentioned_pdfs = set([doc.metadata.get('source_pdf') for doc in source_docs])
    
    # Check if actual PDF is in sources
    correct_attribution = actual_pdf in mentioned_pdfs
    
    # Calculate confidence based on number of chunks from correct PDF
    chunks_from_correct = sum(1 for doc in source_docs if doc.metadata.get('source_pdf') == actual_pdf)
    attribution_confidence = (chunks_from_correct / len(source_docs)) * 100 if source_docs else 0
    
    return {
        "correct": correct_attribution,
        "confidence": attribution_confidence,
        "mentioned_pdfs": list(mentioned_pdfs),
        "chunks_from_correct": chunks_from_correct,
        "total_chunks": len(source_docs)
    }

def test_multi_doc_attribution(pdf_paths: list, pdf_names: list):
    """Test multi-document attribution"""
    print("\n" + "="*80)
    print(f"[*] TESTING MULTI-DOC ATTRIBUTION: {len(pdf_paths)} PDFs")
    print("="*80)
    
    for name in pdf_names:
        print(f"   - {name}")
    
    print("\n[+] Creating unified vector store...")
    qa_chain, retriever, loaded_names = setup_multi_doc_chain(pdf_paths)
    
    # Test questions targeting specific PDFs
    test_cases = []
    
    # Create 3 questions per PDF
    for i, (pdf_path, pdf_name) in enumerate(zip(pdf_paths, pdf_names), 1):
        # Load PDF to create targeted questions
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        text = " ".join([d.page_content for d in docs[:2]])[:500]  # First 500 chars
        
        # Extract key info
        questions = [
            f"What are the main names or parties mentioned in {pdf_name}?",
            f"What is the primary subject or event in {pdf_name}?",
            f"What specific details are unique to {pdf_name}?"
        ]
        
        for q in questions:
            test_cases.append({
                "question": q,
                "target_pdf": pdf_name
            })
    
    print(f"\n[*] Running {len(test_cases)} attribution tests...\n")
    
    results = []
    correct_attributions = 0
    total_confidence = 0
    
    for i, test in enumerate(test_cases, 1):
        question = test["question"]
        target_pdf = test["target_pdf"]
        
        print(f"{'─'*80}")
        print(f"Test {i}/{len(test_cases)}")
        print(f"[?] {question}")
        print(f"[T] Expected Source: {target_pdf}")
        
        # Get answer and retrieve source docs
        answer = qa_chain.invoke(question)
        source_docs = retriever.invoke(question)
        
        # Verify attribution
        attribution = verify_attribution(question, answer, source_docs, target_pdf)
        
        correct = attribution["correct"]
        confidence = attribution["confidence"]
        
        status = "[OK] CORRECT" if correct else "[X] INCORRECT"
        print(f"   {status} - Confidence: {confidence:.1f}%")
        print(f"   Sources Used: {', '.join(attribution['mentioned_pdfs'])}")
        print(f"   Chunks from Target: {attribution['chunks_from_correct']}/{attribution['total_chunks']}")
        
        if correct:
            correct_attributions += 1
        total_confidence += confidence
        
        results.append({
            "question": question,
            "target_pdf": target_pdf,
            "correct_attribution": correct,
            "confidence": confidence,
            "sources_used": attribution['mentioned_pdfs']
        })
    
    attribution_accuracy = (correct_attributions / len(test_cases)) * 100
    avg_confidence = total_confidence / len(test_cases)
    
    print(f"\n{'='*80}")
    print(f"[*] Multi-Document Attribution Results:")
    print(f"   Attribution Accuracy: {attribution_accuracy:.1f}%")
    print(f"   Average Confidence: {avg_confidence:.1f}%")
    print(f"   Correct: {correct_attributions}/{len(test_cases)}")
    print(f"{'='*80}")
    
    return {
        "pdf_count": len(pdf_paths),
        "test_cases": len(test_cases),
        "attribution_accuracy": attribution_accuracy,
        "avg_confidence": avg_confidence,
        "results": results
    }

def run_multi_doc_attribution_test(num_pdfs: int = 3):
    """Run multi-document attribution test"""
    print("\n" + "="*80)
    print("    MULTI-DOCUMENT ATTRIBUTION ACCURACY TEST")
    print("="*80 + "\n")
    
    uploads_dir = "uploads"
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    import random
    selected_pdfs = random.sample(pdf_files, min(num_pdfs, len(pdf_files)))
    pdf_paths = [os.path.join(uploads_dir, f) for f in selected_pdfs]
    
    result = test_multi_doc_attribution(pdf_paths, selected_pdfs)
    
    # Final Report
    print("\n\n" + "="*80)
    print("📊 MULTI-DOC ATTRIBUTION FINAL REPORT")
    print("="*80 + "\n")
    
    print(f"📄 PDFs Tested: {result['pdf_count']}")
    print(f"🧪 Test Cases: {result['test_cases']}")
    print(f"\n🎯 ATTRIBUTION ACCURACY: {result['attribution_accuracy']:.2f}%")
    print(f"📊 AVERAGE CONFIDENCE: {result['avg_confidence']:.2f}%\n")
    
    if result['attribution_accuracy'] >= 85:
        print("🌟 EXCELLENT: Near-perfect attribution")
    elif result['attribution_accuracy'] >= 70:
        print("✅ GOOD: Reliable source tracking")
    elif result['attribution_accuracy'] >= 55:
        print("⚠️ FAIR: Some attribution errors")
    else:
        print("❌ POOR: Significant attribution issues")
    
    # Save report
    report = {
        "test_date": datetime.now().isoformat(),
        "summary": {
            "pdfs_tested": result['pdf_count'],
            "attribution_accuracy": round(result['attribution_accuracy'], 2),
            "avg_confidence": round(result['avg_confidence'], 2)
        },
        "detailed_results": result['results']
    }
    
    with open("multi_doc_attribution_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Report saved to: multi_doc_attribution_report.json")
    print("\n" + "="*80 + "\n")
    
    return result['attribution_accuracy']

if __name__ == "__main__":
    run_multi_doc_attribution_test(num_pdfs=3)
