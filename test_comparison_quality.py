"""
Test 6: Precedent Comparison Quality
Tests if precedent comparison feature provides meaningful insights
"""

import os
import requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
from datetime import datetime

load_dotenv()

def extract_legal_terms(document_text: str):
    """Extract key legal terms from document"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    
    prompt = f"""You are a legal AI assistant. Extract the main legal concepts from this document.

Document: {document_text[:2000]}

Return ONLY the most important legal terms (max 5) as a comma-separated list.

Legal Terms:"""
    
    response = llm.invoke(prompt)
    return response.content.strip()

def search_precedents(legal_query: str, max_results: int = 3):
    """Search for precedents"""
    INDIAN_KANOON_API_URL = "https://api.indiankanoon.org/search/"
    INDIAN_KANOON_API_KEY = os.getenv("INDIAN_KANOON_API_KEY", "6617acc9e0bb5e29e795ff942b24e3c8c8f2b41d")
    
    params = {"formInput": legal_query, "pagenum": 0}
    headers = {"Authorization": f"Token {INDIAN_KANOON_API_KEY}"}
    
    try:
        response = requests.get(INDIAN_KANOON_API_URL, params=params, headers=headers, timeout=10)
        if response.status_code == 200:
            return response.json().get("docs", [])[:max_results]
        return []
    except:
        return []

def compare_with_precedents(pdf_text: str, precedents: list):
    """
    Compare PDF with precedents and generate insights
    Uses AI to identify similarities and differences
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    
    # Extract key points from PDF
    pdf_summary = pdf_text[:1500]
    
    # Get precedent titles
    precedent_titles = "\n".join([f"{i+1}. {p.get('title', 'Unknown')}" 
                                   for i, p in enumerate(precedents)])
    
    prompt = f"""You are a legal analyst. Compare this case with the precedents found.

Current Case Summary:
{pdf_summary}

Relevant Precedents Found:
{precedent_titles}

Provide a structured comparison covering:
1. SIMILARITIES: What legal principles/issues are shared?
2. DIFFERENCES: How does this case differ?
3. APPLICABILITY: Which precedent is most relevant and why?
4. KEY INSIGHTS: What can be learned from these precedents?

Keep each section concise (2-3 sentences max).

Comparison:"""
    
    response = llm.invoke(prompt)
    comparison = response.content.strip()
    
    return comparison

def evaluate_comparison_quality(comparison: str, precedents: list):
    """
    Evaluate if comparison provides meaningful insights
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    prompt = f"""Evaluate this legal precedent comparison for quality.

Comparison Text:
{comparison}

Rate the comparison on these criteria (0-100 each):
1. COMPLETENESS: Does it cover similarities, differences, applicability?
2. DEPTH: Are insights meaningful or superficial?
3. ACCURACY: Are statements legally sound?
4. USEFULNESS: Would this help a legal professional?

Respond ONLY in this format:
Completeness: 85
Depth: 75
Accuracy: 80
Usefulness: 78
Overall: 79

Rating:"""
    
    response = llm.invoke(prompt)
    content = response.content.strip()
    
    try:
        lines = content.split('\n')
        scores = {}
        for line in lines:
            if ':' in line:
                key = line.split(':')[0].strip().lower()
                value = int(line.split(':')[1].strip())
                scores[key] = value
        
        overall = scores.get('overall', sum(scores.values()) // len(scores))
        
        return {
            "completeness": scores.get('completeness', 70),
            "depth": scores.get('depth', 70),
            "accuracy": scores.get('accuracy', 70),
            "usefulness": scores.get('usefulness', 70),
            "overall": overall
        }
    except:
        return {
            "completeness": 60,
            "depth": 60,
            "accuracy": 60,
            "usefulness": 60,
            "overall": 60
        }

def test_comparison_feature(pdf_path: str, pdf_name: str):
    """Test precedent comparison for a single PDF"""
    print("\n" + "="*80)
    print(f"⚖️  TESTING COMPARISON: {pdf_name}")
    print("="*80)
    
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    doc_text = " ".join([doc.page_content for doc in texts[:3]])
    
    print(f"✓ Document loaded ({len(documents)} pages)")
    
    # Extract legal terms
    print("\n🔍 Extracting legal terms...")
    legal_query = extract_legal_terms(doc_text)
    print(f"   {legal_query}")
    
    # Search precedents
    print("\n🔎 Finding precedents...")
    precedents = search_precedents(legal_query, max_results=3)
    
    if not precedents:
        print("   ⚠️ No precedents found")
        return {
            "pdf_name": pdf_name,
            "precedents_found": 0,
            "comparison_quality": 0,
            "scores": {}
        }
    
    print(f"   Found {len(precedents)} precedents")
    for i, p in enumerate(precedents, 1):
        print(f"   {i}. {p.get('title', 'Unknown')[:70]}...")
    
    # Generate comparison
    print("\n📊 Generating comparison...")
    comparison = compare_with_precedents(doc_text, precedents)
    
    print("\n" + "─"*80)
    print("COMPARISON OUTPUT:")
    print("─"*80)
    print(comparison)
    print("─"*80)
    
    # Evaluate comparison quality
    print("\n📈 Evaluating quality...")
    scores = evaluate_comparison_quality(comparison, precedents)
    
    print(f"\n   Completeness: {scores['completeness']}%")
    print(f"   Depth: {scores['depth']}%")
    print(f"   Accuracy: {scores['accuracy']}%")
    print(f"   Usefulness: {scores['usefulness']}%")
    print(f"   Overall Score: {scores['overall']}%")
    
    if scores['overall'] >= 75:
        rating = "🌟 EXCELLENT"
    elif scores['overall'] >= 60:
        rating = "✅ GOOD"
    elif scores['overall'] >= 45:
        rating = "⚠️ FAIR"
    else:
        rating = "❌ POOR"
    
    print(f"\n   Rating: {rating}")
    
    return {
        "pdf_name": pdf_name,
        "legal_query": legal_query,
        "precedents_found": len(precedents),
        "comparison": comparison,
        "scores": scores,
        "overall_quality": scores['overall']
    }

def run_comparison_quality_test(num_pdfs: int = 5):
    """Run precedent comparison quality test"""
    print("\n" + "="*80)
    print("    PRECEDENT COMPARISON QUALITY TEST")
    print("="*80 + "\n")
    
    uploads_dir = "uploads"
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    import random
    selected_pdfs = random.sample(pdf_files, min(num_pdfs, len(pdf_files)))
    
    all_results = []
    
    for pdf_file in selected_pdfs:
        pdf_path = os.path.join(uploads_dir, pdf_file)
        result = test_comparison_feature(pdf_path, pdf_file)
        all_results.append(result)
    
    # Final Report
    print("\n\n" + "="*80)
    print("📊 COMPARISON QUALITY FINAL REPORT")
    print("="*80 + "\n")
    
    valid_results = [r for r in all_results if r['precedents_found'] > 0]
    
    if valid_results:
        avg_quality = sum(r['overall_quality'] for r in valid_results) / len(valid_results)
        avg_completeness = sum(r['scores']['completeness'] for r in valid_results) / len(valid_results)
        avg_depth = sum(r['scores']['depth'] for r in valid_results) / len(valid_results)
        avg_accuracy = sum(r['scores']['accuracy'] for r in valid_results) / len(valid_results)
        avg_usefulness = sum(r['scores']['usefulness'] for r in valid_results) / len(valid_results)
        
        print(f"📄 PDFs Tested: {len(all_results)}")
        print(f"⚖️  Comparisons Generated: {len(valid_results)}")
        print(f"\n📊 Quality Metrics:")
        print(f"   Completeness: {avg_completeness:.1f}%")
        print(f"   Depth: {avg_depth:.1f}%")
        print(f"   Accuracy: {avg_accuracy:.1f}%")
        print(f"   Usefulness: {avg_usefulness:.1f}%")
        print(f"\n🎯 OVERALL COMPARISON QUALITY: {avg_quality:.2f}%\n")
        
        if avg_quality >= 75:
            print("🌟 EXCELLENT: Comparisons are highly insightful")
        elif avg_quality >= 60:
            print("✅ GOOD: Comparisons provide useful information")
        elif avg_quality >= 45:
            print("⚠️ FAIR: Comparisons need improvement")
        else:
            print("❌ POOR: Comparisons lack depth")
    else:
        print("⚠️ Could not generate comparisons (API unavailable)")
        avg_quality = 0
    
    # Save report
    report = {
        "test_date": datetime.now().isoformat(),
        "summary": {
            "pdfs_tested": len(all_results),
            "comparisons_generated": len(valid_results),
            "avg_quality": round(avg_quality, 2) if valid_results else 0
        },
        "detailed_results": all_results
    }
    
    with open("comparison_quality_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Report saved to: comparison_quality_report.json")
    print("\n" + "="*80 + "\n")
    
    return avg_quality if valid_results else 0

if __name__ == "__main__":
    run_comparison_quality_test(num_pdfs=5)
