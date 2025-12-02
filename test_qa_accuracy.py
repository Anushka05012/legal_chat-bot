"""
Q&A Accuracy Test for Legal AI Chatbot
Tests the accuracy of document question answering
"""

import os
import sys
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

# Test cases with ground truth Q&A pairs
# You need to manually verify these answers by reading your actual PDFs
TEST_CASES = [
    {
        "category": "Factual Extraction",
        "questions": [
            {
                "question": "Who are the main parties mentioned in the document?",
                "expected_keywords": ["party", "parties", "plaintiff", "defendant", "complainant", "accused", "petitioner", "respondent"],
                "answer_type": "factual"
            },
            {
                "question": "What is the main legal issue or complaint?",
                "expected_keywords": ["issue", "complaint", "dispute", "case", "matter"],
                "answer_type": "factual"
            },
            {
                "question": "Which court or legal authority is involved?",
                "expected_keywords": ["court", "tribunal", "authority", "judge", "magistrate"],
                "answer_type": "factual"
            }
        ]
    },
    {
        "category": "Legal Analysis",
        "questions": [
            {
                "question": "What legal sections or laws are mentioned in the document?",
                "expected_keywords": ["section", "ipc", "crpc", "act", "code", "law"],
                "answer_type": "legal"
            },
            {
                "question": "What are the key legal arguments presented?",
                "expected_keywords": ["argument", "contention", "submission", "claim"],
                "answer_type": "legal"
            }
        ]
    },
    {
        "category": "Quantitative Information",
        "questions": [
            {
                "question": "Are there any monetary amounts, damages, or compensation mentioned?",
                "expected_keywords": ["amount", "rupees", "₹", "rs", "compensation", "damages", "fine"],
                "answer_type": "numeric"
            },
            {
                "question": "Are there any dates, deadlines, or time periods mentioned?",
                "expected_keywords": ["date", "year", "month", "day", "period", "deadline"],
                "answer_type": "date"
            }
        ]
    },
    {
        "category": "Document Understanding",
        "questions": [
            {
                "question": "What type of legal document is this?",
                "expected_keywords": ["complaint", "petition", "judgment", "order", "contract", "agreement", "fir", "case"],
                "answer_type": "classification"
            },
            {
                "question": "What is the overall purpose or objective of this document?",
                "expected_keywords": ["purpose", "seek", "request", "relief", "pray", "order"],
                "answer_type": "summary"
            }
        ]
    }
]

def setup_qa_chain(pdf_path: str):
    """
    Set up QA chain for a single PDF
    """
    print(f"📄 Loading PDF: {pdf_path}")
    
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)
    
    print(f"✓ Created {len(texts)} text chunks")
    
    # Create vector store
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(texts, embeddings)
    
    # Create QA chain
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
    
    prompt = ChatPromptTemplate.from_template("""
    You are a legal AI assistant analyzing legal documents.
    
    Answer the question based ONLY on the following context from the document.
    If the information is not in the context, say "The information is not available in the document."
    
    Be specific and cite relevant details from the document.
    
    Context:
    {context}
    
    Question: {question}
    
    Answer:
    """)
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])
    
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return qa_chain

def evaluate_answer(ai_answer: str, expected_keywords: list, answer_type: str) -> dict:
    """
    Evaluate AI answer against expected keywords
    """
    ai_answer_lower = ai_answer.lower()
    
    # Check if answer indicates information not available
    not_available_phrases = [
        "not available",
        "not mentioned",
        "not found",
        "does not contain",
        "no information",
        "cannot determine"
    ]
    
    is_not_available = any(phrase in ai_answer_lower for phrase in not_available_phrases)
    
    # Count keyword matches
    matched_keywords = [kw for kw in expected_keywords if kw.lower() in ai_answer_lower]
    match_count = len(matched_keywords)
    total_keywords = len(expected_keywords)
    
    # Calculate confidence score
    if is_not_available:
        confidence = 0.0
        status = "NO_INFO"
    elif match_count == 0:
        confidence = 0.0
        status = "NO_MATCH"
    elif match_count >= total_keywords * 0.5:  # At least 50% keywords matched
        confidence = (match_count / total_keywords) * 100
        status = "GOOD"
    else:
        confidence = (match_count / total_keywords) * 100
        status = "PARTIAL"
    
    # Length check - good answers should be detailed
    word_count = len(ai_answer.split())
    if word_count < 5 and not is_not_available:
        status = "TOO_SHORT"
    
    return {
        "confidence": round(confidence, 2),
        "status": status,
        "matched_keywords": matched_keywords,
        "match_count": match_count,
        "total_keywords": total_keywords,
        "word_count": word_count,
        "is_not_available": is_not_available
    }

def test_single_pdf(pdf_path: str, pdf_name: str):
    """
    Test Q&A accuracy on a single PDF
    """
    print("\n" + "="*80)
    print(f"📄 TESTING PDF: {pdf_name}")
    print("="*80)
    
    try:
        qa_chain = setup_qa_chain(pdf_path)
    except Exception as e:
        print(f"❌ Error loading PDF: {e}")
        return None
    
    results = {
        "pdf_name": pdf_name,
        "categories": {},
        "overall_score": 0,
        "total_questions": 0,
        "successful_answers": 0
    }
    
    for category_data in TEST_CASES:
        category = category_data["category"]
        print(f"\n📋 Category: {category}")
        print("-" * 60)
        
        category_results = []
        
        for test_q in category_data["questions"]:
            question = test_q["question"]
            expected_keywords = test_q["expected_keywords"]
            answer_type = test_q["answer_type"]
            
            print(f"\n❓ Q: {question}")
            
            try:
                # Get AI answer
                ai_answer = qa_chain.invoke(question)
                print(f"🤖 A: {ai_answer[:200]}..." if len(ai_answer) > 200 else f"🤖 A: {ai_answer}")
                
                # Evaluate answer
                evaluation = evaluate_answer(ai_answer, expected_keywords, answer_type)
                
                print(f"📊 Status: {evaluation['status']} | Confidence: {evaluation['confidence']:.1f}% | Keywords: {evaluation['match_count']}/{evaluation['total_keywords']}")
                
                if evaluation['matched_keywords']:
                    print(f"✓ Matched: {', '.join(evaluation['matched_keywords'])}")
                
                category_results.append({
                    "question": question,
                    "answer": ai_answer,
                    "evaluation": evaluation
                })
                
                # Count as successful if confidence > 50% or status is GOOD
                if evaluation['confidence'] >= 50 or evaluation['status'] == "GOOD":
                    results["successful_answers"] += 1
                
                results["total_questions"] += 1
                
            except Exception as e:
                print(f"❌ Error: {e}")
                category_results.append({
                    "question": question,
                    "answer": None,
                    "evaluation": {"error": str(e)}
                })
                results["total_questions"] += 1
        
        results["categories"][category] = category_results
    
    # Calculate overall score
    if results["total_questions"] > 0:
        results["overall_score"] = (results["successful_answers"] / results["total_questions"]) * 100
    
    return results

def run_qa_accuracy_test(num_pdfs: int = 3):
    """
    Run Q&A accuracy test on multiple PDFs
    """
    print("\n" + "🎯"*40)
    print("       LEGAL AI CHATBOT - Q&A ACCURACY TEST")
    print("🎯"*40 + "\n")
    
    uploads_dir = "uploads"
    
    # Get available PDFs
    if not os.path.exists(uploads_dir):
        print(f"❌ Uploads directory not found: {uploads_dir}")
        return
    
    pdf_files = [f for f in os.listdir(uploads_dir) if f.endswith('.pdf')]
    
    if not pdf_files:
        print(f"❌ No PDF files found in {uploads_dir}")
        return
    
    print(f"📂 Found {len(pdf_files)} PDFs in uploads folder")
    print(f"🔬 Testing on {min(num_pdfs, len(pdf_files))} randomly selected PDFs\n")
    
    # Test on first N PDFs (or random selection)
    import random
    selected_pdfs = random.sample(pdf_files, min(num_pdfs, len(pdf_files)))
    
    all_results = []
    total_score = 0
    
    for i, pdf_file in enumerate(selected_pdfs, 1):
        pdf_path = os.path.join(uploads_dir, pdf_file)
        result = test_single_pdf(pdf_path, pdf_file)
        
        if result:
            all_results.append(result)
            total_score += result["overall_score"]
            
            print(f"\n📈 PDF {i} Score: {result['overall_score']:.2f}%")
            print(f"   Successful: {result['successful_answers']}/{result['total_questions']} questions")
    
    # Generate summary report
    print("\n\n" + "="*80)
    print("📊 FINAL REPORT - Q&A ACCURACY TEST")
    print("="*80 + "\n")
    
    if all_results:
        avg_score = total_score / len(all_results)
        total_questions = sum(r["total_questions"] for r in all_results)
        total_successful = sum(r["successful_answers"] for r in all_results)
        
        print(f"📄 PDFs Tested: {len(all_results)}")
        print(f"❓ Total Questions: {total_questions}")
        print(f"✓ Successful Answers: {total_successful}")
        print(f"❌ Failed/Partial: {total_questions - total_successful}")
        print(f"\n🎯 OVERALL Q&A ACCURACY: {avg_score:.2f}%\n")
        
        # Interpretation
        if avg_score >= 85:
            print("🌟 EXCELLENT: Your system has high Q&A accuracy!")
        elif avg_score >= 70:
            print("✅ GOOD: Your system performs well on most questions")
        elif avg_score >= 50:
            print("⚠️ FAIR: System works but needs improvement")
        else:
            print("❌ NEEDS IMPROVEMENT: Consider refining retrieval or prompts")
        
        # Save detailed report
        report = {
            "test_date": datetime.now().isoformat(),
            "summary": {
                "pdfs_tested": len(all_results),
                "total_questions": total_questions,
                "successful_answers": total_successful,
                "overall_accuracy": round(avg_score, 2)
            },
            "detailed_results": all_results
        }
        
        report_file = "qa_accuracy_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Detailed report saved to: {report_file}")
        
        # Category-wise breakdown
        print("\n📋 CATEGORY-WISE PERFORMANCE:")
        print("-" * 60)
        
        category_scores = {}
        for result in all_results:
            for category, questions in result["categories"].items():
                if category not in category_scores:
                    category_scores[category] = {"total": 0, "successful": 0}
                
                for q in questions:
                    category_scores[category]["total"] += 1
                    if q.get("evaluation", {}).get("confidence", 0) >= 50:
                        category_scores[category]["successful"] += 1
        
        for category, stats in category_scores.items():
            if stats["total"] > 0:
                cat_accuracy = (stats["successful"] / stats["total"]) * 100
                print(f"{category:30s}: {cat_accuracy:5.1f}% ({stats['successful']}/{stats['total']})")
    
    else:
        print("❌ No results to report")
    
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    # Test on 3 PDFs (you can change this number)
    run_qa_accuracy_test(num_pdfs=3)
