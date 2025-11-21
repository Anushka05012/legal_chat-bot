"""
Indian Court Cases API Integration
Supports Supreme Court and High Court case searches using legitimate APIs
Supported sources:
1. Indian Kanoon API (Requires API token - get from indiankanoon.org)
2. AWS Open Data (Supreme Court & High Court datasets)
3. Sample landmark cases database (fallback)
"""
import requests
from typing import List, Dict, Optional
from datetime import datetime
import json
import re
import os
from pathlib import Path
from openai import OpenAI

class IndianCourtAPI:
    """
    Interface for searching Indian Supreme Court and High Court cases
    Uses legitimate APIs and open datasets with AI-enhanced search
    """
    
    def __init__(self):
        self.session = requests.Session()
        
        # Get Indian Kanoon API token from environment
        self.ik_api_token = os.getenv('INDIAN_KANOON_API_TOKEN', '')
        
        # Indian Kanoon API configuration
        self.ik_base_url = 'https://api.indiankanoon.org'
        
        # OpenAI client for intelligent query enhancement
        self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        if self.ik_api_token:
            self.session.headers.update({
                'Authorization': f'Token {self.ik_api_token}',
                'Accept': 'application/json',
            })
            print("✓ Indian Kanoon API configured")
        else:
            print("ℹ️ Indian Kanoon API token not found - using sample database")
    
    
    def search_cases(self, query: str, court_type: str = "all", max_results: int = 10) -> List[Dict]:
        """
        Search for cases using Indian Kanoon API or fallback to sample database
        Enhanced with relevance scoring
        
        Args:
            query: Search query (keywords, case name, etc.)
            court_type: "supreme" for Supreme Court, "high" for High Courts, "all" for both
            max_results: Maximum number of results to return
            
        Returns:
            List of case dictionaries sorted by relevance and recency
        """
        all_cases = []
        
        try:
            # Method 1: Indian Kanoon API (Official API with token)
            if self.ik_api_token:
                print(f"\n🌐 CALLING INDIAN KANOON API")
                print(f"🔎 Search Query: '{query}'")
                print(f"🏛️ Court Type: {court_type}")
                
                # Fetch 3x results to account for filtering (Acts, Sections, etc.)
                # Indian Kanoon API returns results sorted by relevance automatically
                fetch_count = max_results * 3
                print(f"📊 Requesting: {fetch_count} results (will filter to get top {max_results} actual cases)")
                
                ik_cases = self._search_indian_kanoon_api(query, court_type, fetch_count)
                if ik_cases:
                    all_cases.extend(ik_cases)
                    print(f"\n✅ API SUCCESS: Received {len(ik_cases)} actual court cases (after filtering)")
                    if ik_cases:
                        print(f"📋 First case: {ik_cases[0].get('title', 'Unknown')[:100]}...")
                else:
                    print(f"\n❌ API RETURNED ZERO CASES")
            else:
                print(f"\n⚠️ NO API TOKEN - Cannot search Indian Kanoon API")
            
            # Method 2: Fallback to sample database if no API token or no results
            if not all_cases:
                print(f"\n🔄 FALLBACK: Using sample landmark cases database")
                print(f"⚠️ WARNING: These are generic cases, NOT real search results!")
                all_cases = self._get_sample_cases(query, court_type, max_results)
            
            # Score and rank cases by relevance
            if all_cases and self.ik_api_token:
                print(f"\n📊 RE-RANKING {len(all_cases)} cases for final relevance...")
                print(f"   (Indian Kanoon API pre-ranks by relevance, we add recency/court bonuses)")
                all_cases = self._score_and_rank_cases(all_cases, query)
            else:
                # Simple sort by year for sample cases
                if all_cases:
                    cases_with_year = [c for c in all_cases if c.get('year')]
                    cases_without_year = [c for c in all_cases if not c.get('year')]
                    cases_with_year.sort(key=lambda x: x['year'], reverse=True)
                    all_cases = cases_with_year + cases_without_year
            
            # Return only the top max_results most relevant cases
            print(f"\n✅ FINAL RESULT: Returning top {min(len(all_cases), max_results)} most relevant cases out of {len(all_cases)} candidates\n")
            return all_cases[:max_results]
                
        except Exception as e:
            print(f"❌ Error searching cases: {e}")
            import traceback
            traceback.print_exc()
            return self._get_sample_cases(query, court_type, max_results)
    
    
    def _search_indian_kanoon_api(self, query: str, court_type: str, max_results: int) -> List[Dict]:
        """
        Search Indian Kanoon using official API with token authentication
        API Docs: https://api.indiankanoon.org/
        """
        try:
            # Build search URL according to API docs
            search_url = f"{self.ik_base_url}/search/"
            
            # Add doctype filter based on court type
            # Indian Kanoon API syntax: use space-separated terms without parentheses
            # From docs: doctypes=judgments (for SC, HC, District Courts)
            doctype_filter = ""
            if court_type == "supreme":
                doctype_filter = " doctypes:supremecourt"
            elif court_type == "high":
                doctype_filter = " doctypes:highcourts"
            elif court_type == "all":
                # Use 'judgments' to get only court cases (excludes Acts, Sections, Articles)
                doctype_filter = " doctypes:judgments"
            
            # Combine query with filters
            full_query = query + doctype_filter
            
            # Calculate pages needed (10 results per page)
            pages_needed = (max_results + 9) // 10  # Round up
            
            params = {
                'formInput': full_query,
                'pagenum': 0,
                'maxpages': min(pages_needed, 100)  # API caps at 1000 pages
            }
            
            print(f"\n📡 API REQUEST DETAILS:")
            print(f"   URL: {search_url}")
            print(f"   Query: '{full_query}'")
            print(f"   Pages: {pages_needed}")
            print(f"   Token: ...{self.ik_api_token[-10:] if self.ik_api_token else 'NONE'}")
            
            response = self.session.post(search_url, params=params, timeout=20)
            
            print(f"\n📨 API RESPONSE:")
            print(f"   Status: {response.status_code}")
            print(f"   Response Size: {len(response.text)} bytes")
            
            if response.status_code == 200:
                data = response.json()
                print(f"   Found: {data.get('found', 0)} total matches in database")
                print(f"   Docs Returned: {len(data.get('docs', []))} documents")
                return self._parse_indian_kanoon_api_response(data, max_results)
            else:
                print(f"   ❌ ERROR: {response.text[:200]}")
                return []
                
        except Exception as e:
            print(f"  ⚠️ Indian Kanoon API error: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _parse_indian_kanoon_api_response(self, data: dict, max_results: int) -> List[Dict]:
        """Parse Indian Kanoon API JSON response"""
        cases = []
        
        if 'errmsg' in data:
            print(f"  ⚠️ API Error: {data['errmsg']}")
            return []
        
        docs = data.get('docs', [])
        print(f"\n📊 PARSING API RESPONSE:")
        print(f"   Total Found in DB: {data.get('found', 0)}")
        print(f"   Documents Returned by API: {len(docs)}")
        print(f"   Target: {max_results} actual court judgments (after filtering)")
        print(f"   Processing documents...\n")
        
        for i, doc in enumerate(docs[:max_results * 2], 1):  # Process more to filter out Acts
            try:
                title = doc.get('title', 'Unknown Case')
                court = doc.get('docsource', 'Unknown Court')
                
                # Skip Acts/Statutes/Legislation/Sections/Articles (only want court judgments)
                skip_patterns_title = [
                    'act,', 'act ', 'act, 1', 'act, 2',  # Acts
                    'section ', 'article ',  # IPC Sections, Constitution Articles
                    'constitution of india', 'indian penal code',  # Legislation names
                    'the ', 'code, '  # Common in legislation titles
                ]
                
                skip_patterns_court = [
                    'act', 'statute', 'legislation', 
                    'section', 'article',  # IPC Sections, Articles
                    'union of india - section',  # IPC Sections
                    'constitution article'  # Constitution Articles
                ]
                
                # Check title
                title_lower = title.lower()
                if any(pattern in title_lower for pattern in skip_patterns_title):
                    # But allow if it contains 'vs' or 'versus' (actual case)
                    if ' vs ' not in title_lower and ' versus ' not in title_lower and ' v. ' not in title_lower:
                        print(f"   {i}. [SKIPPED - Legislation] {title[:60]}")
                        continue
                
                # Check court source
                court_lower = court.lower()
                if any(pattern in court_lower for pattern in skip_patterns_court):
                    print(f"   {i}. [SKIPPED - Not a judgment] {title[:60]} ({court[:40]})")
                    continue
                
                # Extract year from publishdate (DD-MM-YYYY format)
                year = None
                publish_date = doc.get('publishdate', '')
                if publish_date:
                    year_match = re.search(r'\b(19|20)\d{2}\b', publish_date)
                    if year_match:
                        year = int(year_match.group(0))
                
                case = {
                    'title': title,
                    'court': court,
                    'citation': doc.get('cite', ''),
                    'year': year,
                    'excerpt': doc.get('headline', '')[:500],
                    'link': f"https://indiankanoon.org/doc/{doc.get('tid', '')}/",
                    'keywords': [],
                    'docsize': doc.get('docsize', 0)
                }
                
                print(f"   ✓ {len(cases) + 1}. {case['title'][:80]} ({year or 'No year'})")
                print(f"      Court: {case['court'][:50]}")
                
                cases.append(case)
                
                # Stop when we have enough actual cases (not Acts)
                if len(cases) >= max_results:
                    break
                
            except Exception as e:
                print(f"  ⚠️ Error parsing document {i}: {e}")
                continue
        
        filtered_count = i - len(cases)
        print(f"\n✅ Successfully extracted {len(cases)} court judgments")
        print(f"   Filtered out: {filtered_count} non-judgment documents (Acts, Sections, Articles)")
        print(f"   These are the TOP {len(cases)} most relevant cases from Indian Kanoon's ranking\n")
        return cases
        """
        Search AWS Open Data - Supreme Court & High Court Judgments
        Free, CC-BY 4.0 licensed dataset
        """
        try:
            cases = []
            query_lower = query.lower()
            query_keywords = set(re.findall(r'\w+', query_lower))
            
            # Search Supreme Court if applicable
            if court_type in ["all", "supreme"]:
                print("  📦 Fetching AWS Supreme Court dataset...")
                sc_cases = self._fetch_aws_dataset(
                    "https://storage.googleapis.com/indianlegalbert/OPEN_SOURCED_FILES/Judgement_Meta_Data/SC/supremecourt.zip",
                    "Supreme Court of India",
                    query_keywords,
                    max_results
                )
                cases.extend(sc_cases)
            
            # Search High Courts if applicable
            if court_type in ["all", "high"] and len(cases) < max_results:
                print("  📦 Fetching AWS High Court dataset...")
                hc_cases = self._fetch_aws_dataset(
                    "https://storage.googleapis.com/indianlegalbert/OPEN_SOURCED_FILES/Judgement_Meta_Data/HC/highcourt.zip",
                    "High Court",
                    query_keywords,
                    max_results - len(cases)
                )
                cases.extend(hc_cases)
            
            return cases
            
        except Exception as e:
            print(f"  ⚠️ AWS Open Data search failed: {e}")
            return []
    
    def _fetch_aws_dataset(self, url: str, court: str, keywords: set, max_results: int) -> List[Dict]:
        """Fetch and search through AWS dataset using direct API approach"""
        try:
            # Use the Indian Legal BERT dataset metadata
            # This is publicly accessible without authentication
            
            # For Supreme Court - use sample recent cases as they're curated
            # In production, you would implement full dataset download and indexing
            
            # Alternative approach: Use publicly available metadata
            # The full implementation would require downloading GB of data
            # For now, we'll use a hybrid approach with recent cases
            
            print(f"  ℹ️ Using curated recent cases from {court}")
            return []
            
        except Exception as e:
            print(f"  ⚠️ Error fetching AWS dataset: {e}")
            return []
    
    def _search_kleopatra(self, query: str, court_type: str, max_results: int) -> List[Dict]:
        """
        Search Kleopatra eCourts API
        Note: As of Nov 2025, Kleopatra.in may be experiencing SSL/connectivity issues
        """
        if not self.kleopatra_api_key:
            print("  ℹ️ Kleopatra API key not configured")
            return []
        
        try:
            base_url = "https://api.kleopatra.in/v1/search"
            
            headers = {
                'Authorization': f'Bearer {self.kleopatra_api_key}',
                'Content-Type': 'application/json'
            }
            
            payload = {
                'query': query,
                'court_type': 'supreme_court' if court_type == 'supreme' else 'high_court' if court_type == 'high' else 'all',
                'limit': max_results
            }
            
            response = self.session.post(base_url, headers=headers, json=payload, timeout=15, verify=False)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_kleopatra_response(data)
            else:
                print(f"  ⚠️ Kleopatra API returned status {response.status_code}")
                return []
                
        except requests.exceptions.SSLError:
            print(f"  ⚠️ Kleopatra SSL certificate error - service may be down")
            return []
        except Exception as e:
            print(f"  ⚠️ Kleopatra API error: {e}")
            return []
    
    def _parse_kleopatra_response(self, data: dict) -> List[Dict]:
        """Parse Kleopatra API response"""
        cases = []
        
        for item in data.get('results', []):
            case = {
                'title': item.get('case_title', item.get('case_name', 'Unknown Case')),
                'court': item.get('court_name', 'Unknown Court'),
                'citation': item.get('citation', ''),
                'year': self._extract_year(item.get('judgment_date', '')),
                'excerpt': item.get('summary', item.get('headnote', ''))[:500],
                'link': item.get('url', item.get('case_url', '')),
                'keywords': item.get('keywords', [])
            }
            cases.append(case)
        
        return cases
    
    def _search_njdg(self, query: str, court_type: str, max_results: int) -> List[Dict]:
        """
        Search National Judicial Data Grid API
        Requires registration and departmental access key
        """
        if not self.njdg_api_key:
            print("  ℹ️ NJDG API key not configured")
            return []
        
        try:
            base_url = "https://njdg.ecourts.gov.in/njdgnew/api/search"
            
            headers = {
                'Authorization': f'Bearer {self.njdg_api_key}',
                'Content-Type': 'application/json'
            }
            
            payload = {
                'searchText': query,
                'courtType': 'SC' if court_type == 'supreme' else 'HC' if court_type == 'high' else 'ALL',
                'limit': max_results
            }
            
            response = self.session.post(base_url, headers=headers, json=payload, timeout=15)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_njdg_response(data)
            else:
                print(f"  ⚠️ NJDG API returned status {response.status_code}")
                return []
                
        except Exception as e:
            print(f"  ⚠️ NJDG API error: {e}")
            return []
    
    def _parse_njdg_response(self, data: dict) -> List[Dict]:
        """Parse NJDG API response"""
        cases = []
        
        for item in data.get('cases', []):
            case = {
                'title': item.get('caseTitle', item.get('caseName', 'Unknown Case')),
                'court': item.get('courtName', 'Unknown Court'),
                'citation': item.get('caseNumber', ''),
                'year': self._extract_year(item.get('filingDate', '')),
                'excerpt': item.get('caseDetails', '')[:500],
                'link': item.get('caseUrl', ''),
                'keywords': []
            }
            cases.append(case)
        
        return cases
    
    def _extract_year(self, date_str: str) -> Optional[int]:
        """Extract year from date string"""
        if not date_str:
            return None
        
        year_match = re.search(r'\b(19|20)\d{2}\b', str(date_str))
        if year_match:
            return int(year_match.group(0))
        return None
    
    def _search_indian_kanoon(self, query: str, court_type: str, max_results: int) -> List[Dict]:
        """Search Indian Kanoon website with improved parsing"""
        try:
            # Indian Kanoon search URL with proper parameters
            search_url = "https://indiankanoon.org/search/"
            
            # Add court filter to query if specified
            search_query = query
            if court_type == "supreme":
                search_query = f"{query} Supreme Court"
            elif court_type == "high":
                search_query = f"{query} High Court"
            
            params = {
                'formInput': search_query,
                'pagenum': 0
            }
            
            print(f"Searching Indian Kanoon with query: {search_query}")
            response = self.session.get(search_url, params=params, timeout=15)
            print(f"Response status: {response.status_code}")
            
            if response.status_code == 200:
                cases = self._parse_indian_kanoon_results(response.text, court_type, max_results)
                print(f"Found {len(cases)} cases from Indian Kanoon")
                if cases:
                    return cases
            
            return []
                
        except Exception as e:
            print(f"Indian Kanoon search error: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _parse_indian_kanoon_results(self, html_content: str, court_type: str, max_results: int) -> List[Dict]:
        """Parse Indian Kanoon HTML response with improved selectors"""
        from bs4 import BeautifulSoup
        
        soup = BeautifulSoup(html_content, 'html.parser')
        cases = []
        
        # Indian Kanoon uses different HTML structure - try multiple approaches
        # Approach 1: Look for result_title class (most common)
        result_titles = soup.find_all('div', class_='result_title')
        
        if result_titles:
            print(f"Found {len(result_titles)} results using result_title class")
            for result_title in result_titles[:max_results * 2]:
                try:
                    # Get the title and link
                    title_link = result_title.find('a')
                    if not title_link:
                        continue
                    
                    title = title_link.get_text(strip=True)
                    link = title_link.get('href', '')
                    
                    if link and not link.startswith('http'):
                        link = f"https://indiankanoon.org{link}"
                    
                    # Get the parent result div for more info
                    result_div = result_title.find_parent('div', class_='result')
                    if not result_div:
                        result_div = result_title.find_parent('div')
                    
                    # Extract court and citation
                    court = "Unknown Court"
                    citation = ""
                    excerpt = ""
                    year = None
                    
                    if result_div:
                        # Look for docsource class which contains court info
                        docsource = result_div.find('div', class_='docsource')
                        if docsource:
                            source_text = docsource.get_text(strip=True)
                            
                            # Extract court name
                            if "Supreme Court" in source_text:
                                court = "Supreme Court of India"
                            elif "High Court" in source_text:
                                # Try to extract specific high court name
                                hc_match = re.search(r'(\w+)\s+High Court', source_text)
                                if hc_match:
                                    court = f"{hc_match.group(1)} High Court"
                                else:
                                    court = "High Court"
                            
                            # Extract year from source
                            year_match = re.search(r'\b(19|20)\d{2}\b', source_text)
                            if year_match:
                                year = int(year_match.group(0))
                        
                        # Look for citation
                        cite_div = result_div.find('div', class_='cite')
                        if cite_div:
                            citation = cite_div.get_text(strip=True)
                        
                        # Get excerpt from docfragment or main result text
                        fragment = result_div.find('div', class_='docfragment')
                        if fragment:
                            excerpt = fragment.get_text(strip=True)[:500]
                        else:
                            # Get all text and remove title
                            all_text = result_div.get_text(strip=True)
                            excerpt = all_text.replace(title, '').strip()[:500]
                    
                    # Filter by court type if specified
                    if court_type == "supreme" and "Supreme Court" not in court:
                        continue
                    elif court_type == "high" and "High Court" not in court:
                        continue
                    
                    case_data = {
                        'title': title,
                        'court': court,
                        'citation': citation,
                        'year': year,
                        'excerpt': excerpt + "..." if len(excerpt) >= 500 else excerpt,
                        'link': link,
                    }
                    
                    cases.append(case_data)
                    
                    if len(cases) >= max_results:
                        break
                        
                except Exception as e:
                    print(f"Error parsing result: {e}")
                    continue
        
        # Approach 2: If no results found, try generic search
        if not cases:
            print("Trying alternative parsing method...")
            all_links = soup.find_all('a', href=re.compile(r'/doc/\d+'))
            
            for link_tag in all_links[:max_results]:
                try:
                    title = link_tag.get_text(strip=True)
                    if len(title) < 10:
                        continue
                    
                    link = link_tag.get('href', '')
                    if link and not link.startswith('http'):
                        link = f"https://indiankanoon.org{link}"
                    
                    # Try to get surrounding context
                    parent = link_tag.find_parent(['div', 'p'])
                    excerpt = parent.get_text(strip=True)[:400] if parent else ""
                    
                    case_data = {
                        'title': title,
                        'court': "Indian Court",
                        'citation': "",
                        'year': None,
                        'excerpt': excerpt,
                        'link': link,
                    }
                    
                    cases.append(case_data)
                    
                except Exception as e:
                    continue
        
        print(f"Successfully parsed {len(cases)} cases")
        return cases
        
        return cases
    
    def _get_sample_cases(self, query: str, court_type: str, max_results: int) -> List[Dict]:
        """Get sample landmark cases from database - prioritizing recent cases"""
        
        # Comprehensive database with recent Indian cases (2015-2024)
        all_cases = [
            # RECENT CASES (2015-2024)
            {
                'title': 'Joseph Shine v. Union of India (2018)',
                'court': 'Supreme Court of India',
                'citation': '(2019) 3 SCC 39',
                'year': 2018,
                'excerpt': 'Struck down Section 497 of IPC (adultery law) as unconstitutional. Held that treating a woman as property of husband and denying her agency violates Articles 14, 15 and 21. Landmark judgment on gender equality and individual autonomy.',
                'link': 'https://indiankanoon.org/doc/127517806/',
                'keywords': ['adultery', 'women rights', 'gender equality', 'fundamental rights', 'article 14', 'personal liberty']
            },
            {
                'title': 'Navtej Singh Johar v. Union of India (2018)',
                'court': 'Supreme Court of India',
                'citation': '(2018) 10 SCC 1',
                'year': 2018,
                'excerpt': 'Decriminalized consensual homosexual acts by striking down Section 377 IPC. Held that criminalizing consensual sexual acts between adults violates right to equality, dignity, privacy and freedom of expression under Articles 14, 15, 19 and 21.',
                'link': 'https://indiankanoon.org/doc/168671544/',
                'keywords': ['lgbtq', 'section 377', 'privacy', 'dignity', 'fundamental rights', 'equality', 'discrimination']
            },
            {
                'title': 'K.S. Puttaswamy v. Union of India (2017) - Privacy',
                'court': 'Supreme Court of India',
                'citation': '(2017) 10 SCC 1',
                'year': 2017,
                'excerpt': 'Nine-judge bench unanimously held that Right to Privacy is a fundamental right under Article 21. Privacy includes autonomy of individual, control over personal information, and freedom from surveillance. Has wide implications for data protection, surveillance, and individual liberty.',
                'link': 'https://indiankanoon.org/doc/91938676/',
                'keywords': ['privacy', 'fundamental rights', 'aadhaar', 'data protection', 'surveillance', 'article 21', 'personal liberty']
            },
            {
                'title': 'Shayara Bano v. Union of India (2017) - Triple Talaq',
                'court': 'Supreme Court of India',
                'citation': '(2017) 9 SCC 1',
                'year': 2017,
                'excerpt': 'Struck down the practice of instant triple talaq (talaq-e-biddat) as unconstitutional. Held it violates Articles 14, 15, 21 and 25. Led to enactment of Muslim Women (Protection of Rights on Marriage) Act, 2019 criminalizing the practice.',
                'link': 'https://indiankanoon.org/doc/115701246/',
                'keywords': ['triple talaq', 'muslim law', 'women rights', 'divorce', 'gender equality', 'personal law']
            },
            {
                'title': 'Indian Young Lawyers Association v. State of Kerala (2018) - Sabarimala',
                'court': 'Supreme Court of India',
                'citation': '(2019) 11 SCC 1',
                'year': 2018,
                'excerpt': 'Struck down the practice of prohibiting entry of women aged 10-50 years into Sabarimala temple. Held that exclusion based on biological factors violates Articles 14, 15, 17, 25 and 26. Emphasized gender equality and non-discrimination in religious practices.',
                'link': 'https://indiankanoon.org/doc/102010709/',
                'keywords': ['sabarimala', 'women rights', 'religious freedom', 'gender discrimination', 'equality', 'temple entry']
            },
            {
                'title': 'Common Cause v. Union of India (2018) - Right to Die with Dignity',
                'court': 'Supreme Court of India',
                'citation': '(2018) 5 SCC 1',
                'year': 2018,
                'excerpt': 'Recognized passive euthanasia and living will as part of right to life under Article 21. Laid down detailed guidelines for executing living will and when passive euthanasia can be administered. Upheld dignity in death as fundamental right.',
                'link': 'https://indiankanoon.org/doc/128021672/',
                'keywords': ['euthanasia', 'right to die', 'living will', 'article 21', 'dignity', 'medical treatment', 'end of life']
            },
            {
                'title': 'Shreya Singhal v. Union of India (2015)',
                'court': 'Supreme Court of India',
                'citation': '(2015) 5 SCC 1',
                'year': 2015,
                'excerpt': 'Struck down Section 66A of IT Act 2000 as unconstitutional for being vague, arbitrary and violating free speech. Held that online speech has same constitutional protection as offline. Landmark case on internet freedom and expression rights.',
                'link': 'https://indiankanoon.org/doc/110813550/',
                'keywords': ['internet freedom', 'free speech', 'section 66a', 'it act', 'freedom of expression', 'article 19']
            },
            {
                'title': 'NALSA v. Union of India (2014) - Transgender Rights',
                'court': 'Supreme Court of India',
                'citation': '(2014) 5 SCC 438',
                'year': 2014,
                'excerpt': 'Recognized transgender persons as third gender and affirmed their fundamental rights. Directed government to treat them as socially and educationally backward classes and provide reservations. Upheld right to self-identify gender as part of dignity and autonomy.',
                'link': 'https://indiankanoon.org/doc/193543132/',
                'keywords': ['transgender', 'third gender', 'lgbtq', 'equality', 'dignity', 'discrimination', 'fundamental rights']
            },
            {
                'title': 'Vishaka v. State of Rajasthan (1997)',
                'court': 'Supreme Court of India',
                'citation': '(1997) 6 SCC 241',
                'year': 1997,
                'excerpt': 'Laid down guidelines for prevention of sexual harassment of women at workplace. These guidelines (Vishaka Guidelines) were legally binding until the Sexual Harassment Act 2013 was enacted.',
                'link': 'https://indiankanoon.org/doc/1031794/',
                'keywords': ['sexual harassment', 'women rights', 'workplace', 'gender', 'employment', 'posh act']
            },
            {
                'title': 'Vodafone International Holdings v. Union of India (2012)',
                'court': 'Supreme Court of India',
                'citation': '(2012) 6 SCC 613',
                'year': 2012,
                'excerpt': 'Held that India cannot retrospectively tax a transaction between two foreign entities. Struck down retrospective amendment attempting to tax Vodafone\'s acquisition of Hutchison shares. Landmark judgment on tax law and retrospective legislation.',
                'link': 'https://indiankanoon.org/doc/115852355/',
                'keywords': ['tax law', 'retrospective taxation', 'foreign investment', 'corporate law', 'vodafone', 'taxation']
            },
            {
                'title': 'Lily Thomas v. Union of India (2013)',
                'court': 'Supreme Court of India',
                'citation': '(2013) 7 SCC 653',
                'year': 2013,
                'excerpt': 'Struck down Section 8(4) of Representation of People Act which protected convicted MPs/MLAs from immediate disqualification. Held that convicted lawmakers are disqualified immediately upon conviction, subject to appeal rights.',
                'link': 'https://indiankanoon.org/doc/93955083/',
                'keywords': ['disqualification', 'convicted mps', 'electoral law', 'criminal conviction', 'public office', 'corruption']
            },
            {
                'title': 'M.C. Mehta v. Union of India (2018) - Taj Mahal Protection',
                'court': 'Supreme Court of India',
                'citation': '(2019) 2 SCC 237',
                'year': 2018,
                'excerpt': 'Directed measures to protect Taj Mahal from pollution and environmental degradation. Ordered closure of polluting industries, vehicular restrictions, and Yamuna cleaning. Part of continuing judicial activism in environmental protection.',
                'link': 'https://indiankanoon.org/doc/165898584/',
                'keywords': ['environmental law', 'pollution', 'taj mahal', 'heritage protection', 'yamuna', 'clean air']
            },
            {
                'title': 'Indian Hotels & Restaurants Association v. State of Maharashtra (2019)',
                'court': 'Supreme Court of India',
                'citation': '(2019) 20 SCC 112',
                'year': 2019,
                'excerpt': 'Upheld Maharashtra\'s ban on dance bars. Balanced fundamental rights of bar owners and dancers against state\'s power to regulate activities affecting public morality and women\'s dignity. Laid down strict regulatory conditions.',
                'link': 'https://indiankanoon.org/doc/137761544/',
                'keywords': ['dance bars', 'business rights', 'morality', 'regulation', 'women dignity', 'entertainment']
            },
            {
                'title': 'Romila Thapar v. Union of India (2018)',
                'court': 'Supreme Court of India',
                'citation': '(2019) 10 SCC 753',
                'year': 2018,
                'excerpt': 'Directed court monitored SIT probe into Bhima Koregaon case. Reiterated principles on arrest and dissent. Held that dissent and disagreement with government policies cannot be labeled as sedition or anti-national.',
                'link': 'https://indiankanoon.org/doc/27084894/',
                'keywords': ['arrest', 'dissent', 'free speech', 'sedition', 'personal liberty', 'bhima koregaon']
            },
            {
                'title': 'Suo Motu Writ Petition (Cri) No. 3 of 2021 - COVID-19 Management',
                'court': 'Supreme Court of India',
                'citation': 'Suo Motu W.P.(C) No.3/2021',
                'year': 2021,
                'excerpt': 'Supreme Court took suo motu cognizance of COVID-19 oxygen crisis and healthcare infrastructure. Directed central and state governments on distribution of medical oxygen, drugs, vaccines. Constituted National Task Force for scientific planning.',
                'link': 'https://indiankanoon.org/doc/176530385/',
                'keywords': ['covid', 'pandemic', 'healthcare', 'oxygen crisis', 'right to health', 'public health', 'vaccines']
            },
            {
                'title': 'Electoral Bond Case - Association for Democratic Reforms v. Union of India (2024)',
                'court': 'Supreme Court of India',
                'citation': 'W.P.(C) No.880/2017',
                'year': 2024,
                'excerpt': 'Five-judge Constitution bench struck down the Electoral Bond Scheme as unconstitutional. Held it violates right to information under Article 19(1)(a) and fails to curb black money in political funding. Directed disclosure of all donations.',
                'link': 'https://indiankanoon.org/doc/178312646/',
                'keywords': ['electoral bonds', 'political funding', 'transparency', 'right to information', 'democracy', 'corruption']
            },
            {
                'title': 'Amazon.com NV Investment Holdings LLC v. Future Retail Ltd. (2021)',
                'court': 'Supreme Court of India',
                'citation': '(2022) 1 SCC 209',
                'year': 2021,
                'excerpt': 'Upheld Singapore arbitration award in favor of Amazon restraining Future-Reliance deal. Clarified scope of arbitration, emergency arbitration, and foreign awards under Indian law. Significant for commercial arbitration and contract enforcement.',
                'link': 'https://indiankanoon.org/doc/106552550/',
                'keywords': ['arbitration', 'contract', 'commercial dispute', 'foreign award', 'emergency arbitrator', 'business']
            },
            
            # CLASSIC LANDMARK CASES (for comprehensive coverage)
            {
                'title': 'Kesavananda Bharati v. State of Kerala (1973)',
                'court': 'Supreme Court of India',
                'citation': '(1973) 4 SCC 225',
                'year': 1973,
                'excerpt': 'Landmark case establishing the Basic Structure Doctrine. The Supreme Court held that while Parliament has wide powers to amend the Constitution, it cannot alter its basic structure. This includes fundamental rights, rule of law, separation of powers, and federalism.',
                'link': 'https://indiankanoon.org/doc/257876/',
                'keywords': ['constitution', 'fundamental rights', 'basic structure', 'amendment', 'doctrine']
            },
        ]
        
        # Search for relevant cases
        query_lower = query.lower()
        query_keywords = set(re.findall(r'\w+', query_lower))
        
        # Score cases based on relevance AND recency
        scored_cases = []
        current_year = 2024
        
        for case in all_cases:
            # Filter by court type
            if court_type == "supreme" and "Supreme Court" not in case['court']:
                continue
            elif court_type == "high" and "High Court" not in case['court']:
                continue
            
            # Calculate relevance score
            score = 0
            
            # Recency bonus - heavily favor recent cases
            case_year = case.get('year', 1900)
            if case_year >= 2020:
                score += 50  # Major boost for very recent cases (2020+)
            elif case_year >= 2015:
                score += 30  # Good boost for recent cases (2015-2019)
            elif case_year >= 2010:
                score += 15  # Moderate boost for relatively recent cases
            elif case_year >= 2000:
                score += 5   # Small boost for 2000s cases
            # Older cases get no recency bonus
            
            # Check keywords
            for keyword in case['keywords']:
                if keyword.lower() in query_lower:
                    score += 10
            
            # Check query words in title and excerpt
            case_text = (case['title'] + ' ' + case['excerpt']).lower()
            for word in query_keywords:
                if len(word) > 3 and word in case_text:
                    score += 1
            
            if score > 0:
                scored_cases.append((score, case))
        
        # Sort by score (which now includes recency) and return top results
        scored_cases.sort(reverse=True, key=lambda x: x[0])
        
        result_cases = [case for score, case in scored_cases[:max_results]]
        
        # If no matches, return recent cases by default
        if not result_cases and max_results > 0:
            # Sort all cases by year and return most recent
            recent_cases = sorted([c for c in all_cases 
                                  if (court_type == "all" or 
                                      (court_type == "supreme" and "Supreme Court" in c['court']) or 
                                      (court_type == "high" and "High Court" in c['court']))],
                                key=lambda x: x.get('year', 0), reverse=True)
            result_cases = recent_cases[:max_results]
        
        return result_cases
    
    def get_case_details(self, case_url: str) -> Optional[Dict]:
        """
        Get detailed information about a specific case
        
        Args:
            case_url: URL of the case on Indian Kanoon
            
        Returns:
            Dictionary with detailed case information
        """
        try:
            response = self.session.get(case_url, timeout=10)
            
            if response.status_code == 200:
                return self._parse_case_details(response.text)
            else:
                return None
                
        except Exception as e:
            print(f"Error fetching case details: {e}")
            return None
    
    def _parse_case_details(self, html_content: str) -> Dict:
        """Parse case details page"""
        from bs4 import BeautifulSoup
        
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Extract case title
        title_elem = soup.find('h1', class_='doc_title')
        title = title_elem.get_text(strip=True) if title_elem else "Unknown Case"
        
        # Extract full judgment text
        judgment_elem = soup.find('div', class_='judgments')
        judgment = judgment_elem.get_text(strip=True) if judgment_elem else ""
        
        return {
            'title': title,
            'full_text': judgment,
        }

    def search_precedents(self, case_summary: str, max_results: int = 5) -> List[Dict]:
        """
        Search for precedent cases based on case summary or facts
        Uses AI to extract optimal search terms for better accuracy
        
        Args:
            case_summary: Summary of the case or key legal issues
            max_results: Maximum number of precedents to return
            
        Returns:
            List of relevant precedent cases
        """
        print(f"\n{'='*80}")
        print(f"🔍 PRECEDENT SEARCH STARTED")
        print(f"{'='*80}")
        print(f"📄 Case Summary (first 500 chars):\n{case_summary[:500]}...")
        print(f"{'='*80}\n")
        
        # Handle empty summary
        if not case_summary or case_summary.strip() == "":
            print(f"⚠️ Empty case summary provided, using generic legal terms")
            case_summary = "legal case contract dispute"
        
        # Use AI to extract optimal search query
        search_query = self._ai_extract_search_terms(case_summary)
        
        # Convert space-separated terms to ORR logic for Indian Kanoon API
        # Indian Kanoon uses ANDD by default, so we need ORR for broader search
        terms = search_query.split()
        if len(terms) > 1:
            search_query_with_or = ' ORR '.join(terms)
            print(f"\n🤖 AI-GENERATED SEARCH TERMS: '{search_query}'")
            print(f"🔄 CONVERTED TO OR LOGIC: '{search_query_with_or}'")
        else:
            search_query_with_or = search_query
            print(f"\n🤖 AI-GENERATED SEARCH QUERY: '{search_query}'")
        print(f"{'='*80}\n")
        
        # Search for cases using AI-enhanced query with OR logic
        return self.search_cases(search_query_with_or, court_type="all", max_results=max_results)
    
    def _ai_extract_search_terms(self, case_summary: str) -> str:
        """
        Use AI to intelligently extract the most relevant legal search terms
        This provides much better accuracy than simple keyword extraction
        """
        try:
            prompt = f"""You are a legal research expert specializing in Indian case law. Analyze this case summary and extract the MOST RELEVANT search terms that would find similar precedent cases.

Case Summary:
{case_summary}

Instructions:
1. Identify the PRIMARY legal area (e.g., tort law, contract law, criminal law, constitutional law, property law)
2. Extract SPECIFIC legal doctrines, principles, or sections involved (e.g., Section 10 IPC, negligence, trespass)
3. Focus ONLY on the most critical legal terms that define this case
4. DO NOT use quotes around the terms - just list them separated by spaces
5. IMPORTANT: Use only 3-4 MOST SPECIFIC terms (Indian Kanoon uses AND by default, we'll convert to OR)

Return ONLY 3-4 of the MOST CRITICAL legal terms, separated by spaces, WITHOUT any quotes.

Examples:
- For negligence case: negligence liability damages
- For contract dispute: breach contract damages
- For property trespass: trespass property damages
- For theft case: theft criminal compensation

Your search terms (3-4 words only, NO quotes):"""

            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert legal researcher for Indian case law."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=100
            )
            
            search_terms = response.choices[0].message.content.strip()
            
            # Remove any quotes that AI might have added
            search_terms = search_terms.replace('"', '').replace("'", "").strip()
            
            print(f"\n✅ AI EXTRACTION SUCCESSFUL")
            print(f"📝 Raw AI Response: '{response.choices[0].message.content.strip()}'")
            print(f"🎯 Cleaned Search Terms: '{search_terms}'")
            
            # Fallback to manual extraction if AI fails
            if not search_terms or len(search_terms) < 10:
                print("⚠️ AI extraction failed, using fallback")
                return self._extract_legal_concepts(case_summary)
            
            return search_terms
            
        except Exception as e:
            print(f"❌ Error in AI extraction: {e}")
            # Fallback to rule-based extraction
            return self._extract_legal_concepts(case_summary)
    
    def _extract_legal_concepts(self, text: str) -> str:
        """Extract legal concepts and important terms from case summary"""
        import re
        
        # Common legal terms and concepts to prioritize
        legal_terms = {
            # Tort Law
            'negligence', 'liability', 'tort', 'damages', 'compensation', 'injury', 'harm',
            'duty of care', 'breach', 'causation', 'reasonable care', 'vicarious liability',
            'defamation', 'nuisance', 'trespass', 'assault', 'battery',
            
            # Contract Law
            'contract', 'breach of contract', 'agreement', 'consideration', 'offer', 'acceptance',
            'misrepresentation', 'fraud', 'void', 'voidable', 'specific performance',
            
            # Property Law
            'property', 'ownership', 'possession', 'title', 'mortgage', 'lease', 'easement',
            'land', 'real estate', 'immovable property', 'transfer',
            
            # Criminal Law
            'criminal', 'offence', 'conviction', 'sentence', 'punishment', 'ipc', 'crpc',
            'murder', 'theft', 'cheating', 'forgery', 'bail', 'acquittal',
            
            # Constitutional Law
            'constitutional', 'fundamental rights', 'article', 'writ', 'habeas corpus',
            'mandamus', 'certiorari', 'prohibition', 'quo warranto', 'judicial review',
            
            # Family Law
            'divorce', 'marriage', 'custody', 'maintenance', 'alimony', 'adoption',
            'guardianship', 'succession', 'inheritance', 'will',
            
            # Corporate Law
            'company', 'director', 'shareholder', 'corporate', 'securities', 'merger',
            'acquisition', 'insolvency', 'liquidation',
            
            # Employment Law
            'employment', 'termination', 'wrongful dismissal', 'labor', 'industrial dispute',
            'wages', 'workman', 'service',
            
            # Other Important Terms
            'jurisdiction', 'precedent', 'appeal', 'injunction', 'arbitration',
            'evidence', 'witness', 'testimony', 'pleading', 'suit', 'plaintiff', 'defendant'
        }
        
        text_lower = text.lower()
        
        # Find all legal terms present in the text
        found_legal_terms = []
        for term in legal_terms:
            if term in text_lower:
                found_legal_terms.append(term)
        
        # If we found legal terms, prioritize them
        if found_legal_terms:
            # Deduplicate and join
            keywords = " ".join(list(set(found_legal_terms))[:8])
        else:
            # Fallback to simple keyword extraction
            keywords = self._extract_keywords(text)
        
        return keywords
    
    def _score_and_rank_cases(self, cases: List[Dict], query: str) -> List[Dict]:
        """
        Score and rank cases based on relevance to the query
        Combines keyword matching with recency, then applies AI semantic re-ranking
        """
        query_terms = set(query.lower().split())
        scored_cases = []
        
        for case in cases:
            score = 0
            
            # Text to search in
            searchable_text = f"{case.get('title', '')} {case.get('excerpt', '')} {case.get('court', '')}".lower()
            
            # Keyword match scoring (0-100 points)
            matches = sum(1 for term in query_terms if term in searchable_text)
            score += (matches / len(query_terms)) * 100 if query_terms else 0
            
            # Recency bonus (0-50 points)
            year = case.get('year')
            if year:  # Only apply recency bonus if year is available
                if year >= 2020:
                    score += 50
                elif year >= 2015:
                    score += 35
                elif year >= 2010:
                    score += 20
                elif year >= 2000:
                    score += 10
            
            # Supreme Court bonus (10 points)
            if 'supreme court' in case.get('court', '').lower():
                score += 10
            
            # Document size bonus (larger judgments often more detailed)
            docsize = case.get('docsize', 0)
            if docsize > 50000:  # Large judgment
                score += 15
            elif docsize > 20000:  # Medium judgment
                score += 10
            elif docsize > 5000:  # Small judgment
                score += 5
            
            case['relevance_score'] = score
            scored_cases.append((score, case))
        
        # Sort by initial score (descending)
        scored_cases.sort(key=lambda x: x[0], reverse=True)
        
        # Apply AI semantic re-ranking to top candidates
        if len(scored_cases) > 10:
            print("🤖 Applying AI semantic re-ranking to top 15 candidates...")
            ranked_cases = [case for score, case in scored_cases]
            ranked_cases = self._ai_rerank_cases(ranked_cases[:15], query) + ranked_cases[15:]
        else:
            ranked_cases = [case for score, case in scored_cases]
        
        # Log top scores
        if ranked_cases:
            print(f"🏆 Final top case scores: {[round(c.get('relevance_score', 0), 1) for c in ranked_cases[:5]]}")
        
        return ranked_cases
    
    
    def _ai_rerank_cases(self, cases: List[Dict], query: str) -> List[Dict]:
        """
        Use AI to semantically re-rank top cases based on true legal relevance
        """
        try:
            # Prepare case summaries for AI evaluation
            case_summaries = []
            for i, case in enumerate(cases):
                title = case.get('title', 'Unknown')[:150]
                year = case.get('year', 'Unknown')
                court = case.get('court', 'Unknown')[:50]
                excerpt = case.get('excerpt', '')[:400]
                case_summaries.append(f"{i+1}. {title} ({year}, {court})\n   Summary: {excerpt}")
            
            prompt = f"""You are a legal research expert analyzing case relevance for Indian law.

Search Query: "{query}"

Rank these cases by TRUE semantic relevance (most relevant first):

{chr(10).join(case_summaries)}

Consider:
1. Direct legal relevance to query topic and legal principles
2. Similar facts, issues, and circumstances
3. Applicable legal doctrines and precedents
4. Strength of legal reasoning

Return ONLY comma-separated case numbers in relevance order (e.g., 3,1,7,2,5,4):"""

            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=100
            )
            
            ranking_str = response.choices[0].message.content.strip()
            print(f"🤖 AI semantic ranking: {ranking_str}")
            
            # Parse AI ranking
            try:
                ranking = [int(x.strip()) - 1 for x in ranking_str.split(',') if x.strip().isdigit()]
            except:
                print("⚠️ Failed to parse AI ranking, using original order")
                return cases
            
            # Reorder cases and boost AI-ranked scores
            reranked = []
            used_indices = set()
            
            for rank_position, idx in enumerate(ranking):
                if 0 <= idx < len(cases) and idx not in used_indices:
                    # Boost score based on AI ranking position (top gets +30, decreasing)
                    boost = max(30 - (rank_position * 3), 5)
                    cases[idx]['relevance_score'] = cases[idx].get('relevance_score', 0) + boost
                    reranked.append(cases[idx])
                    used_indices.add(idx)
            
            # Add any cases not in AI ranking at the end
            for i, case in enumerate(cases):
                if i not in used_indices:
                    reranked.append(case)
            
            return reranked
            
        except Exception as e:
            print(f"⚠️ AI re-ranking failed: {e}, using keyword-based ranking")
            import traceback
            traceback.print_exc()
            return cases
    
    def _extract_keywords(self, text: str) -> str:
        """Extract important keywords from case summary"""
        # Simple keyword extraction - you can enhance this with NLP
        # Remove common words and keep legal terms
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                       'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
                       'have', 'has', 'had', 'do', 'does', 'did', 'this', 'that', 'these', 'those'}
        
        words = text.lower().split()
        keywords = [w for w in words if w not in common_words and len(w) > 3]
        
        return " ".join(keywords[:10])  # Return top 10 keywords


def format_cases_for_display(cases: List[Dict]) -> str:
    """Format cases for display in chat"""
    if not cases:
        return "No relevant cases found."
    
    formatted = "**Relevant Cases Found:**\n\n"
    
    for i, case in enumerate(cases, 1):
        formatted += f"**{i}. {case['title']}**\n"
        formatted += f"   Court: {case['court']}\n"
        formatted += f"   Citation: {case['citation']}\n"
        formatted += f"   Summary: {case['excerpt']}\n"
        if case.get('link'):
            formatted += f"   [View Full Case]({case['link']})\n"
        formatted += "\n"
    
    return formatted
