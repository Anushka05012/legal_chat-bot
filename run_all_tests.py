"""
Master Test Suite - Run All Accuracy Tests
Executes all 6 accuracy tests and generates comprehensive report
"""

import subprocess
import json
import time
from datetime import datetime

def run_test_script(script_name: str, test_name: str):
    """Run a test script and capture results"""
    print("\n" + "🔷"*40)
    print(f"    STARTING: {test_name}")
    print("🔷"*40 + "\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            ["python", script_name],
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout
        )
        
        elapsed = time.time() - start_time
        
        print(result.stdout)
        
        if result.returncode == 0:
            print(f"\n✅ {test_name} completed in {elapsed:.1f}s")
            return {
                "test_name": test_name,
                "status": "success",
                "elapsed_time": round(elapsed, 2)
            }
        else:
            print(f"\n❌ {test_name} failed")
            print(f"Error: {result.stderr}")
            return {
                "test_name": test_name,
                "status": "failed",
                "error": result.stderr,
                "elapsed_time": round(elapsed, 2)
            }
    
    except subprocess.TimeoutExpired:
        print(f"\n⏱️ {test_name} timed out after 10 minutes")
        return {
            "test_name": test_name,
            "status": "timeout",
            "elapsed_time": 600
        }
    
    except Exception as e:
        print(f"\n❌ {test_name} error: {str(e)}")
        return {
            "test_name": test_name,
            "status": "error",
            "error": str(e)
        }

def load_test_results():
    """Load results from all test report files"""
    results = {}
    
    report_files = {
        "qa_accuracy": "qa_accuracy_report_v2.json",
        "retrieval_quality": "retrieval_quality_report.json",
        "precedent_accuracy": "precedent_accuracy_report.json",
        "multi_doc_attribution": "multi_doc_attribution_report.json",
        "performance_benchmarks": "performance_benchmark_report.json",
        "comparison_quality": "comparison_quality_report.json"
    }
    
    for test_key, filename in report_files.items():
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                results[test_key] = json.load(f)
        except FileNotFoundError:
            results[test_key] = None
    
    return results

def generate_master_report(test_execution, test_results):
    """Generate comprehensive master report"""
    print("\n\n" + "="*80)
    print("📊 MASTER ACCURACY TEST REPORT")
    print("="*80 + "\n")
    
    print("🧪 Test Execution Summary:\n")
    
    total_time = 0
    passed = 0
    failed = 0
    
    for exec_result in test_execution:
        status_icon = "✅" if exec_result['status'] == 'success' else "❌"
        print(f"   {status_icon} {exec_result['test_name']}: {exec_result['status'].upper()} ({exec_result['elapsed_time']}s)")
        total_time += exec_result['elapsed_time']
        
        if exec_result['status'] == 'success':
            passed += 1
        else:
            failed += 1
    
    print(f"\n⏱️ Total Execution Time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"✅ Passed: {passed}/6")
    print(f"❌ Failed: {failed}/6")
    
    # Extract key metrics from results
    print("\n\n" + "="*80)
    print("📈 KEY PERFORMANCE METRICS")
    print("="*80 + "\n")
    
    metrics = {}
    
    if test_results['qa_accuracy']:
        metrics['Q&A Accuracy'] = f"{test_results['qa_accuracy']['summary']['overall_accuracy']}%"
    
    if test_results['retrieval_quality']:
        metrics['Retrieval Precision'] = f"{test_results['retrieval_quality']['summary']['overall_precision']}%"
    
    if test_results['precedent_accuracy']:
        metrics['Precedent Relevance'] = f"{test_results['precedent_accuracy']['summary']['overall_relevance']}%"
    
    if test_results['multi_doc_attribution']:
        metrics['Multi-Doc Attribution'] = f"{test_results['multi_doc_attribution']['summary']['attribution_accuracy']}%"
    
    if test_results['performance_benchmarks']:
        perf = test_results['performance_benchmarks']['summary']
        metrics['Avg Query Time'] = f"{perf['avg_query_time']}s"
        metrics['Cache Speedup'] = f"{perf['cache_speedup']}%"
    
    if test_results['comparison_quality']:
        metrics['Comparison Quality'] = f"{test_results['comparison_quality']['summary']['avg_quality']}%"
    
    for metric, value in metrics.items():
        print(f"   • {metric}: {value}")
    
    # Overall assessment
    print("\n\n" + "="*80)
    print("🎯 OVERALL SYSTEM ASSESSMENT")
    print("="*80 + "\n")
    
    # Calculate overall score (weighted average)
    scores = []
    
    if test_results['qa_accuracy']:
        scores.append(test_results['qa_accuracy']['summary']['overall_accuracy'])
    
    if test_results['retrieval_quality']:
        scores.append(test_results['retrieval_quality']['summary']['overall_precision'])
    
    if test_results['precedent_accuracy'] and test_results['precedent_accuracy']['summary']['overall_relevance'] > 0:
        scores.append(test_results['precedent_accuracy']['summary']['overall_relevance'])
    
    if test_results['multi_doc_attribution']:
        scores.append(test_results['multi_doc_attribution']['summary']['attribution_accuracy'])
    
    if test_results['comparison_quality'] and test_results['comparison_quality']['summary']['avg_quality'] > 0:
        scores.append(test_results['comparison_quality']['summary']['avg_quality'])
    
    if scores:
        overall_score = sum(scores) / len(scores)
        print(f"📊 Overall System Score: {overall_score:.2f}%\n")
        
        if overall_score >= 80:
            print("🌟 EXCELLENT: System performs exceptionally well")
            print("   Ready for production deployment")
        elif overall_score >= 70:
            print("✅ GOOD: System meets quality standards")
            print("   Suitable for deployment with minor improvements")
        elif overall_score >= 60:
            print("⚠️ FAIR: System needs optimization")
            print("   Requires improvements before production")
        else:
            print("❌ NEEDS WORK: System requires significant improvements")
            print("   Major optimizations needed")
    
    # Save master report
    master_report = {
        "test_date": datetime.now().isoformat(),
        "execution_summary": test_execution,
        "test_results": test_results,
        "key_metrics": metrics,
        "overall_score": round(overall_score, 2) if scores else 0
    }
    
    with open("MASTER_TEST_REPORT.json", 'w', encoding='utf-8') as f:
        json.dump(master_report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Master report saved to: MASTER_TEST_REPORT.json")
    print("\n" + "="*80 + "\n")

def run_all_tests():
    """Run all accuracy tests in sequence"""
    print("\n" + "="*80)
    print("    LEGAL AI CHATBOT - COMPREHENSIVE ACCURACY TEST SUITE")
    print("="*80 + "\n")
    
    print("This will run 6 comprehensive tests:")
    print("   [1] Q&A Accuracy (already completed)")
    print("   [2] Retrieval Quality")
    print("   [3] Precedent Discovery Accuracy")
    print("   [4] Multi-Document Attribution")
    print("   [5] Performance Benchmarks")
    print("   [6] Precedent Comparison Quality")
    
    print("\n⏱️ Estimated time: 10-15 minutes")
    print("\n" + "="*80 + "\n")
    
    tests = [
        ("test_retrieval_quality.py", "Test 2: Retrieval Quality"),
        ("test_precedent_accuracy.py", "Test 3: Precedent Discovery Accuracy"),
        ("test_multi_doc_attribution.py", "Test 4: Multi-Document Attribution"),
        ("test_performance_benchmarks.py", "Test 5: Performance Benchmarks"),
        ("test_comparison_quality.py", "Test 6: Comparison Quality")
    ]
    
    test_execution = []
    
    for script, name in tests:
        result = run_test_script(script, name)
        test_execution.append(result)
        time.sleep(2)  # Brief pause between tests
    
    # Load all results
    test_results = load_test_results()
    
    # Generate master report
    generate_master_report(test_execution, test_results)
    
    print("\n✅ All tests completed!")
    print("📊 Check MASTER_TEST_REPORT.json for comprehensive results")

if __name__ == "__main__":
    print("\n[!] NOTE: Make sure you have already run test_qa_accuracy_v2.py")
    print("    (Test 1: Q&A Accuracy should be completed with 81.89% result)\n")
    
    # Auto-start without user input
    run_all_tests()
