"""
Test 3: Precedent Discovery Accuracy
Tests if court cases found are actually relevant to the query
"""

import requests
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
import json
from datetime import datetime

load_dotenv()

def extract_legal_terms(document_text: str):
    """Extract key legal terms from document for precedent search"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    
    prompt = f"""You are a legal AI assistant. Extract the main legal concepts, charges, or sections from this document summary.

Document: {document_text[:2000]}

Return ONLY the most important legal terms (max 5) as a comma-separated list. Examples:
- "Section 302 IPC, Murder, Criminal Conspiracy"
- "Section 420 IPC, Cheating, Fraud"
- "Negligence, Medical Malpractice, Section 304A IPC"

Legal Terms:"""
    
    response = llm.invoke(prompt)
    return response.content.strip()

def search_precedents_api(legal_query: str, max_results: int = 5):
    """Search for precedents using Indian Kanoon API"""
    INDIAN_KANOON_API_URL = "https://api.indiankanoon.org/search/"
    INDIAN_KANOON_API_KEY = os.getenv("INDIAN_KANOON_API_KEY", "6617acc9e0bb5e29e795ff942b24e3c8c8f2b41d")
    
    params = {
        "formInput": legal_query,
        "pagenum": 0
    }
    headers = {
        "Authorization": f"Token {INDIAN_KANOON_API_KEY}"
    }
    
    try:
        response = requests.get(INDIAN_KANOON_API_URL, params=params, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            docs = data.get("docs", [])
            return docs[:max_results]
        return []
    except Exception as e:
        print(f"   ⚠️ API Error: {str(e)}")
        return []

def evaluate_precedent_relevance(precedent: dict, legal_query: str):
    """
    Evaluate if found precedent is actually relevant to the query
    Uses AI to assess relevance
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    title = precedent.get("title", "")
    
    prompt = f"""You are evaluating legal precedent relevance.

Query Terms: {legal_query}
Found Case: {title}

Rate relevance from 0-100%:
- 90-100%: Directly applicable (same charges/sections)
- 70-89%: Highly relevant (similar legal issues)
- 50-69%: Somewhat relevant (related area of law)
- 30-49%: Loosely related (same broad category)
- 0-29%: Not relevant (different legal domain)

Respond with ONLY a number (0-100) and brief reason.
Format: "85 - Same IPC section discussed" or "45 - Different but related criminal matter"

Evaluation:"""
    
    response = llm.invoke(prompt)
    content = response.content.strip()
    
    try:
        # Extract score
        score = int(content.split()[0])
        reason = content[content.find('-')+1:].strip() if '-' in content else "No reason given"
        return score, reason
    except:
        return 50, "Could not parse evaluation"

def test_precedent_discovery(pdf_path: str, pdf_name: str):
    """Test precedent discovery for a single PDF"""
    print("\n" + "="*80)
    print(f"⚖️  TESTING PRECEDENTS: {pdf_name}")
    print("="*80)
    
    # Load and extract text
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    
    # Get document summary
    doc_text = " ".join([doc.page_content for doc in texts[:3]])  # First 3 chunks
    
    print(f"✓ Analyzing document ({len(documents)} pages)")
    
    # Extract legal terms
    print("\n🔍 Extracting legal terms...")
    legal_query = extract_legal_terms(doc_text)
    print(f"   Found: {legal_query}")
    
    # Search precedents
    print("\n🔎 Searching for precedents...")
    precedents = search_precedents_api(legal_query, max_results=5)
    
    if not precedents:
        print("   ⚠️ No precedents found (API issue or no matches)")
        return {
            "pdf_name": pdf_name,
            "legal_query": legal_query,
            "precedents_found": 0,
            "avg_relevance": 0,
            "evaluations": []
        }
    
    print(f"   Retrieved: {len(precedents)} cases\n")
    
    # Evaluate each precedent
    print("📊 Evaluating Relevance:\n")
    evaluations = []
    total_relevance = 0
    
    for i, precedent in enumerate(precedents, 1):
        title = precedent.get("title", "Unknown Case")
        print(f"   {i}. {title[:80]}...")
        
        score, reason = evaluate_precedent_relevance(precedent, legal_query)
        total_relevance += score
        
        rating = "🌟 EXCELLENT" if score >= 80 else "✅ GOOD" if score >= 60 else "⚠️ FAIR" if score >= 40 else "❌ POOR"
        print(f"      Score: {score}% - {rating}")
        print(f"      Reason: {reason}\n")
        
        evaluations.append({
            "title": title,
            "relevance_score": score,
            "reason": reason
        })
    
    avg_relevance = total_relevance / len(precedents) if precedents else 0
    
    print(f"📈 Average Relevance: {avg_relevance:.1f}%")
    
    return {
        "pdf_name": pdf_name,
        "legal_query": legal_query,
        "precedents_found": len(precedents),
        "avg_relevance": avg_relevance,
        "evaluations": evaluations
    }

def run_precedent_accuracy_test(num_pdfs: int = 5):
    """Run precedent discovery test on multiple PDFs"""
    print("\n" + "="*80)
    print("    PRECEDENT DISCOVERY ACCURACY TEST")
    print("="*80 + "\n")
    
    uploads_dir = "uploads"
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    import random
    selected_pdfs = random.sample(pdf_files, min(num_pdfs, len(pdf_files)))
    
    all_results = []
    
    for pdf_file in selected_pdfs:
        pdf_path = os.path.join(uploads_dir, pdf_file)
        result = test_precedent_discovery(pdf_path, pdf_file)
        all_results.append(result)
    
    # Final Report
    print("\n\n" + "="*80)
    print("📊 PRECEDENT DISCOVERY FINAL REPORT")
    print("="*80 + "\n")
    
    valid_results = [r for r in all_results if r['precedents_found'] > 0]
    
    if valid_results:
        overall_relevance = sum(r['avg_relevance'] for r in valid_results) / len(valid_results)
        total_precedents = sum(r['precedents_found'] for r in valid_results)
        
        print(f"📄 PDFs Tested: {len(all_results)}")
        print(f"⚖️  Total Precedents Found: {total_precedents}")
        print(f"\n🎯 OVERALL RELEVANCE SCORE: {overall_relevance:.2f}%\n")
        
        if overall_relevance >= 75:
            print("🌟 EXCELLENT: Precedents are highly relevant")
        elif overall_relevance >= 60:
            print("✅ GOOD: Most precedents are useful")
        elif overall_relevance >= 45:
            print("⚠️ FAIR: Precedents have moderate relevance")
        else:
            print("❌ NEEDS IMPROVEMENT: Many irrelevant precedents")
    else:
        print("⚠️ Could not retrieve precedents (API may be unavailable)")
        overall_relevance = 0
    
    # Save report
    report = {
        "test_date": datetime.now().isoformat(),
        "summary": {
            "pdfs_tested": len(all_results),
            "overall_relevance": round(overall_relevance, 2) if valid_results else 0,
            "total_precedents": sum(r['precedents_found'] for r in all_results)
        },
        "detailed_results": all_results
    }
    
    with open("precedent_accuracy_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Report saved to: precedent_accuracy_report.json")
    print("\n" + "="*80 + "\n")
    
    return overall_relevance if valid_results else 0

if __name__ == "__main__":
    run_precedent_accuracy_test(num_pdfs=5)
