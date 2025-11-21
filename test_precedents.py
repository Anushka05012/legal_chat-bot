"""
Test script to check precedent finding functionality
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Mock case summary
case_summary = """
This case involves a contract dispute between two parties. 
The plaintiff claims breach of contract. The defendant argues 
the contract was void due to misrepresentation. Key legal 
issues include contractual obligations, breach of contract, 
and damages.
"""

print("Testing precedent search...")
print(f"Case Summary: {case_summary[:100]}...")
print("-" * 80)

from court_api import IndianCourtAPI

api = IndianCourtAPI()

# Extract keywords
keywords = api._extract_keywords(case_summary)
print(f"\n📝 Extracted Keywords: {keywords}")
print("-" * 80)

# Search for precedents
print(f"\n🔍 Searching for precedents...")
precedents = api.search_precedents(case_summary, max_results=3)

if precedents:
    print(f"\n✓ Found {len(precedents)} precedent cases:")
    for i, case in enumerate(precedents, 1):
        print(f"\n{i}. {case['title']}")
        print(f"   Court: {case['court']}")
        print(f"   Year: {case.get('year', 'N/A')}")
        print(f"   Citation: {case['citation']}")
        print(f"   Link: {case.get('link', 'N/A')}")
else:
    print("\n❌ No precedents found")
