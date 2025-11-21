import os
import uuid
import json
from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from court_api import IndianCourtAPI, format_cases_for_display
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# Check for OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in .env file. Please add it.")


app = FastAPI()

templates = Jinja2Templates(directory="templates")
court_api = IndianCourtAPI()

UPLOAD_FOLDER = 'uploads'
VECTOR_STORE_FOLDER = 'vector_stores'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_STORE_FOLDER, exist_ok=True)

conversations = {}

MAX_PDFS = 3  # Maximum number of PDFs per session

def get_qa_chain(chat_id: str):
    """
    Creates a QA chain that can answer questions from multiple PDFs.
    Combines all vector stores for cross-document analysis.
    """
    chat_session = conversations.get(chat_id)
    if not chat_session or not chat_session.get('pdfs'):
        return None
    
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
    embeddings = OpenAIEmbeddings()
    
    # Load all vector stores and merge them
    all_vector_stores = []
    for pdf_info in chat_session['pdfs']:
        vector_store_path = os.path.join(VECTOR_STORE_FOLDER, pdf_info['vector_id'])
        if os.path.exists(vector_store_path):
            vs = FAISS.load_local(vector_store_path, embeddings, allow_dangerous_deserialization=True)
            all_vector_stores.append(vs)
    
    if not all_vector_stores:
        return None
    
    # Merge all vector stores for cross-document search
    combined_vector_store = all_vector_stores[0]
    for vs in all_vector_stores[1:]:
        combined_vector_store.merge_from(vs)
    
    retriever = combined_vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 8})

    # Build document context string
    num_docs = len(chat_session['pdfs'])
    doc_names = ', '.join([pdf['filename'] for pdf in chat_session['pdfs']])
    
    template = f"""You are a legal AI assistant specializing in Indian law. You have access to {num_docs} document(s): {doc_names}

When analyzing these documents:
- For single document: Provide detailed analysis of that document
- For multiple documents: Compare and contrast them, identify patterns, similarities, and differences
- Always cite which document you're referring to when discussing specific points
- Provide comprehensive responses with clear structure

When answering questions, provide:
- Clear headings and subheadings
- Numbered points for multiple items
- Relevant legal provisions (sections, acts, codes)
- Detailed analysis of each legal issue
- Cross-document comparisons when applicable
- Supporting facts from the documents

Format your response professionally with proper structure, not casual conversation.

Context from documents: {{context}}

Question: {{question}}

Provide a detailed legal analysis:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

def get_document_summary(chat_id: str) -> str:
    """Extract key facts and legal issues from all uploaded documents"""
    qa_chain = get_qa_chain(chat_id)
    chat_session = conversations.get(chat_id)
    
    if not qa_chain or not chat_session:
        print(f"⚠️ No QA chain available for chat_id: {chat_id}")
        return ""
    
    try:
        num_docs = len(chat_session['pdfs'])
        doc_list = ', '.join([pdf['filename'] for pdf in chat_session['pdfs']])
        
        if num_docs == 1:
            summary_question = """Provide a detailed summary of this legal document including:
1. Main parties involved
2. Key legal issues
3. Facts of the case
4. Legal arguments presented
5. Main points or claims"""
        else:
            summary_question = f"""Provide a comprehensive summary of all {num_docs} legal documents ({doc_list}) including:
1. Main parties involved in each case
2. Key legal issues across all cases
3. Facts of each case
4. Common legal themes or patterns
5. How these cases relate to each other
6. Main points or claims from each document

Organize by document and highlight cross-document connections."""
        
        print(f"📝 Invoking QA chain for summary of {num_docs} document(s)...")
        summary = qa_chain.invoke(summary_question)
        print(f"✓ Summary generated: {len(summary)} characters")
        return summary
    except Exception as e:
        print(f"❌ Error in get_document_summary: {e}")
        import traceback
        traceback.print_exc()
        return ""

def compare_with_precedents(chat_id: str, precedent_cases: list) -> str:
    """Compare uploaded case with precedent cases using AI - returns table format + summary"""
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
    
    # Get document summary
    doc_summary = get_document_summary(chat_id)
    
    if not doc_summary:
        return "Unable to analyze the uploaded document."
    
    # Prepare precedent cases summary
    precedents_text = "\n\n".join([
        f"**{case['title']}** ({case.get('year', 'N/A')})\n{case['court']}\n{case['citation']}\n{case['excerpt']}"
        for case in precedent_cases
    ])
    
    comparison_template = """You are a legal expert analyzing case similarities.

**Uploaded Case/Document:**
{uploaded_case}

**Precedent Cases:**
{precedent_cases}

**Task:** Provide a detailed comparison in the following format:

1. **COMPARISON TABLE:** Create a markdown table comparing each precedent case with the uploaded case on these dimensions:
   - Case Name & Year
   - Similarity Score (High/Medium/Low)
   - Key Legal Issues Overlap
   - Factual Similarities
   - Applicable Legal Principles
   
2. **DETAILED ANALYSIS:** After the table, provide:
   - **Most Relevant Cases:** Which 2-3 precedents are most applicable and why
   - **Common Legal Principles:** Key legal principles that apply across cases
   - **Distinguishing Factors:** How the uploaded case differs from precedents
   - **Strategic Recommendations:** How to use these precedents effectively

Format the table properly with | separators for easy reading."""
    
    prompt = ChatPromptTemplate.from_template(comparison_template)
    chain = prompt | llm | StrOutputParser()
    
    try:
        comparison = chain.invoke({
            "uploaded_case": doc_summary,
            "precedent_cases": precedents_text
        })
        return comparison
    except Exception as e:
        return f"Error performing comparison: {str(e)}"


@app.get("/", response_class=HTMLResponse, name="index")
async def read_root(request: Request):
    """
    Serves the initial page with the file upload form.
    """
    return templates.TemplateResponse("index.html", {"request": request, "chat_id": None})

@app.post("/upload", response_class=RedirectResponse)
async def handle_upload(pdf_file: UploadFile = File(...)):
    """
    Handles first PDF upload, processing, and redirection to the chat page.
    Creates a new session for multi-PDF support.
    """
    if not pdf_file.filename.endswith('.pdf'):
        return RedirectResponse(url="/", status_code=303)

    chat_id = str(uuid.uuid4())
    vector_id = str(uuid.uuid4())
    
    filepath = os.path.join(UPLOAD_FOLDER, f"{vector_id}.pdf")
    with open(filepath, "wb") as f:
        content = await pdf_file.read()
        f.write(content)

    loader = PyPDFLoader(filepath)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings()
    vector_store_path = os.path.join(VECTOR_STORE_FOLDER, vector_id)
    vector_store = FAISS.from_documents(texts, embeddings)
    vector_store.save_local(vector_store_path)

    # Initialize conversation session with multi-PDF support
    conversations[chat_id] = {
        'pdfs': [{
            'filename': pdf_file.filename,
            'vector_id': vector_id,
            'filepath': filepath
        }],
        'history': [],
        'precedent_cases': None  # Will be populated after first Find
    }

    return RedirectResponse(url=f"/chat/{chat_id}", status_code=303)

@app.post("/upload-additional/{chat_id}")
async def upload_additional_pdf(chat_id: str, pdf_file: UploadFile = File(...)):
    """
    Handles additional PDF uploads (up to MAX_PDFS total).
    Adds to existing session for cross-document analysis.
    """
    chat_session = conversations.get(chat_id)
    
    if not chat_session:
        return JSONResponse({"error": "Invalid session"}, status_code=400)
    
    if len(chat_session['pdfs']) >= MAX_PDFS:
        return JSONResponse({
            "error": f"Maximum {MAX_PDFS} PDFs allowed per session"
        }, status_code=400)
    
    if not pdf_file.filename.endswith('.pdf'):
        return JSONResponse({"error": "Only PDF files allowed"}, status_code=400)
    
    try:
        vector_id = str(uuid.uuid4())
        filepath = os.path.join(UPLOAD_FOLDER, f"{vector_id}.pdf")
        
        with open(filepath, "wb") as f:
            content = await pdf_file.read()
            f.write(content)
        
        loader = PyPDFLoader(filepath)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.split_documents(documents)
        embeddings = OpenAIEmbeddings()
        vector_store_path = os.path.join(VECTOR_STORE_FOLDER, vector_id)
        vector_store = FAISS.from_documents(texts, embeddings)
        vector_store.save_local(vector_store_path)
        
        # Add to session
        chat_session['pdfs'].append({
            'filename': pdf_file.filename,
            'vector_id': vector_id,
            'filepath': filepath
        })
        
        # Clear precedent cache when new PDF added
        chat_session['precedent_cases'] = None
        
        return JSONResponse({
            "success": True,
            "message": f"Added {pdf_file.filename}",
            "total_pdfs": len(chat_session['pdfs']),
            "pdfs": [pdf['filename'] for pdf in chat_session['pdfs']]
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.delete("/remove-pdf/{chat_id}/{pdf_index}")
async def remove_pdf(chat_id: str, pdf_index: int):
    """
    Removes a specific PDF from the session.
    """
    chat_session = conversations.get(chat_id)
    
    if not chat_session:
        return JSONResponse({"error": "Invalid session"}, status_code=400)
    
    if pdf_index < 0 or pdf_index >= len(chat_session['pdfs']):
        return JSONResponse({"error": "Invalid PDF index"}, status_code=400)
    
    if len(chat_session['pdfs']) == 1:
        return JSONResponse({
            "error": "Cannot remove the last PDF. Upload a new document instead."
        }, status_code=400)
    
    try:
        # Remove PDF
        removed_pdf = chat_session['pdfs'].pop(pdf_index)
        
        # Clear precedent cache
        chat_session['precedent_cases'] = None
        
        return JSONResponse({
            "success": True,
            "message": f"Removed {removed_pdf['filename']}",
            "total_pdfs": len(chat_session['pdfs']),
            "pdfs": [pdf['filename'] for pdf in chat_session['pdfs']]
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/chat/{chat_id}", response_class=HTMLResponse)
async def chat_page(request: Request, chat_id: str):
    """
    Displays the chat interface with support for multiple documents.
    """
    chat_session = conversations.get(chat_id)
    if not chat_session:
        return RedirectResponse(url="/")

    return templates.TemplateResponse("index.html", {
        "request": request,
        "chat_id": chat_id,
        "pdfs": chat_session['pdfs'],
        "max_pdfs": MAX_PDFS,
        "conversation": chat_session['history']
    })

@app.post("/ask/{chat_id}", response_class=RedirectResponse)
async def ask_question(chat_id: str, question: str = Form(...)):
    """
    Receives a question, gets the answer from the QA chain, and updates the conversation.
    Enhanced to answer questions about both the uploaded PDF and found precedent cases.
    """
    qa_chain = get_qa_chain(chat_id)
    chat_session = conversations.get(chat_id)

    if qa_chain and chat_session:
        try:
            # Check if question is about precedent cases
            precedent_keywords = ['case', 'precedent', 'judgment', 'ruling', 'court', 'citation']
            is_about_precedent = any(keyword in question.lower() for keyword in precedent_keywords)
            
            # Check if we have cached precedent cases
            has_precedents = 'precedent_cases' in chat_session and chat_session['precedent_cases']
            
            if is_about_precedent and has_precedents:
                # Question is about precedents - provide context from cached cases
                precedent_context = "\n\n**Available Precedent Cases:**\n\n"
                for i, case in enumerate(chat_session['precedent_cases'], 1):
                    precedent_context += f"{i}. **{case['title']}**\n"
                    precedent_context += f"   - Court: {case['court']}\n"
                    precedent_context += f"   - Citation: {case['citation']}\n"
                    precedent_context += f"   - Excerpt: {case.get('excerpt', 'N/A')}\n"
                    if case.get('link'):
                        precedent_context += f"   - Link: {case['link']}\n"
                    precedent_context += "\n"
                
                # Use LLM to answer with precedent context
                llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
                prompt_template = f"""You are a legal AI assistant. The user has found the following precedent cases and is asking a question about them.

{precedent_context}

User's uploaded document context (if relevant):
{{pdf_context}}

User's question: {question}

Provide a detailed answer about the precedent case(s) mentioned. If the question refers to a specific case by number or name, focus on that case. If asking for comparison or analysis, use information from the precedents listed above."""

                # Get some context from PDF as well
                pdf_context = qa_chain.invoke(question)
                
                answer = llm.invoke(prompt_template.format(pdf_context=pdf_context[:500])).content
            else:
                # Normal Q&A about the uploaded PDF
                answer = qa_chain.invoke(question)
                
        except Exception as e:
            answer = f"Sorry, I encountered an error: {str(e)}"
        
        chat_session['history'].append({'user': question, 'bot': answer})
    
    return RedirectResponse(url=f"/chat/{chat_id}", status_code=303)

@app.post("/search-cases/{chat_id}")
async def search_cases(chat_id: str, query: str = Form(...), court_type: str = Form("all")):
    """
    Search for court cases based on query
    """
    chat_session = conversations.get(chat_id)
    
    if not chat_session:
        return JSONResponse({"error": "Invalid session"}, status_code=400)
    
    try:
        cases = court_api.search_cases(query, court_type=court_type, max_results=5)
        formatted_cases = format_cases_for_display(cases)
        
        # Add to conversation history
        chat_session['history'].append({
            'user': f"Search cases: {query}",
            'bot': formatted_cases,
            'cases': cases
        })
        
        return JSONResponse({
            "success": True,
            "cases": cases,
            "formatted": formatted_cases
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/find-precedents/{chat_id}")
async def find_precedents(chat_id: str, compare: bool = Form(False)):
    """
    Find precedent cases based on the uploaded PDF content and optionally compare them.
    Optimized: Reuses cached precedents for comparison instead of re-searching.
    """
    print(f"\n{'='*80}")
    print(f"📋 Find Precedents Request: chat_id={chat_id}, compare={compare}")
    print(f"{'='*80}")
    
    chat_session = conversations.get(chat_id)
    
    if not chat_session:
        print(f"❌ Invalid session: {chat_id}")
        return JSONResponse({"error": "Invalid session"}, status_code=400)
    
    # Get PDF content summary
    qa_chain = get_qa_chain(chat_id)
    if not qa_chain:
        print(f"❌ No document loaded for session: {chat_id}")
        return JSONResponse({"error": "No document loaded"}, status_code=400)
    
    try:
        # Check if we're comparing and already have cached precedents
        if compare and 'precedent_cases' in chat_session:
            print(f"✅ OPTIMIZATION: Reusing cached precedents (no re-search needed)")
            cases = chat_session['precedent_cases']
            print(f"✓ Using {len(cases)} previously found cases")
        else:
            # Need to search for precedents
            print(f"📄 Extracting document summary...")
            summary = get_document_summary(chat_id)
            print(f"✓ Summary extracted: {summary[:200]}...")
            
            print(f"🔍 Searching for precedents...")
            cases = court_api.search_precedents(summary, max_results=5)
            print(f"✓ Found {len(cases) if cases else 0} cases")
            
            # Cache the precedents in session for future comparison
            if cases:
                chat_session['precedent_cases'] = cases
                print(f"💾 Cached {len(cases)} precedents in session for future comparison")
        
        if cases:
            comparison = None
            if compare:
                # Perform detailed comparison using cached cases
                print(f"📊 Performing comparison analysis...")
                comparison = compare_with_precedents(chat_id, cases)
                
                formatted_result = f"**Detailed Comparison Analysis:**\n\n{comparison}\n\n**Cases Referenced:**\n\n"
                for i, case in enumerate(cases, 1):
                    formatted_result += f"**{i}. {case['title']}**\n"
                    formatted_result += f"   Court: {case['court']}\n"
                    formatted_result += f"   Citation: {case['citation']}\n"
                    if case.get('link'):
                        formatted_result += f"   [View Full Case]({case['link']})\n"
                    formatted_result += "\n"
            else:
                formatted_result = format_cases_for_display(cases)
            
            # Add to conversation history
            chat_session['history'].append({
                'user': "Compare with precedent cases" if compare else "Find similar precedent cases",
                'bot': formatted_result,
                'cases': cases
            })
            
            return JSONResponse({
                "success": True,
                "cases": cases,
                "formatted": formatted_result,
                "comparison": comparison,
                "has_precedents": True  # Signal that precedents are now available
            })
        else:
            return JSONResponse({
                "success": False,
                "message": "No similar precedent cases found.",
                "has_precedents": False
            })
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ Error in find_precedents: {error_details}")
        return JSONResponse({"error": str(e), "details": error_details}, status_code=500)