"""Test live search from Indian Kanoon"""
from court_api import IndianCourtAPI

def test_search():
    api = IndianCourtAPI()
    
    # Test 1: Search for contract cases
    print("\n" + "="*80)
    print("TEST 1: Searching for 'contract breach' cases...")
    print("="*80)
    cases = api.search_cases("contract breach", court_type="all", max_results=5)
    
    if cases:
        print(f"\n✓ Found {len(cases)} cases:\n")
        for i, case in enumerate(cases, 1):
            print(f"{i}. {case['title']}")
            print(f"   Court: {case['court']}")
            print(f"   Year: {case.get('year', 'N/A')}")
            print(f"   Citation: {case['citation']}")
            print(f"   Link: {case['link']}")
            print(f"   Excerpt: {case['excerpt'][:150]}...")
            print()
    else:
        print("✗ No cases found")
    
    # Test 2: Search for property cases
    print("\n" + "="*80)
    print("TEST 2: Searching for 'property dispute' in Supreme Court...")
    print("="*80)
    cases = api.search_cases("property dispute", court_type="supreme", max_results=5)
    
    if cases:
        print(f"\n✓ Found {len(cases)} cases:\n")
        for i, case in enumerate(cases, 1):
            print(f"{i}. {case['title']}")
            print(f"   Court: {case['court']}")
            print(f"   Year: {case.get('year', 'N/A')}")
            print(f"   Citation: {case['citation']}")
            print()
    else:
        print("✗ No cases found")
    
    # Test 3: Search for recent rights cases
    print("\n" + "="*80)
    print("TEST 3: Searching for 'fundamental rights' cases...")
    print("="*80)
    cases = api.search_cases("fundamental rights privacy", court_type="all", max_results=5)
    
    if cases:
        print(f"\n✓ Found {len(cases)} cases:\n")
        for i, case in enumerate(cases, 1):
            print(f"{i}. {case['title']}")
            print(f"   Court: {case['court']}")
            print(f"   Year: {case.get('year', 'N/A')}")
            print()
    else:
        print("✗ No cases found")

if __name__ == "__main__":
    test_search()
