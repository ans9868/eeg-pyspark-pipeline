#!/usr/bin/env python3
"""
Comprehensive test runner for all integration tests.

This script runs all integration tests including:
- Unified split tests (unit and integration)
- Transformation validation tests
- Within-subject split tests
- Data leakage tests
"""

import sys
import subprocess
import os
from pathlib import Path

def run_test(test_file: str, test_type: str):
    """Run a specific test file and report results."""
    print(f"\n{'='*80}")
    print(f"🧪 RUNNING {test_type.upper()} TESTS: {test_file}")
    print(f"{'='*80}")
    
    try:
        # Run the test
        result = subprocess.run([
            sys.executable, test_file
        ], capture_output=True, text=True, cwd=Path(__file__).parent)
        
        if result.returncode == 0:
            print(f"✅ {test_type} tests PASSED")
            print(result.stdout)
            return True
        else:
            print(f"❌ {test_type} tests FAILED")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Error running {test_type} tests: {e}")
        return False

def main():
    """Run all integration tests."""
    print("🚀 COMPREHENSIVE INTEGRATION TEST SUITE")
    print("="*80)
    print("Running all integration tests for the EEG PySpark pipeline")
    print("="*80)
    
    # Get test directory
    test_dir = Path(__file__).parent
    
    # Define test files and their types
    test_suites = [
        ("test_unified_split_unit.py", "unified split unit"),
        ("test_unified_intra_split_integration.py", "unified split integration"),
        ("test_transformation_validation_integration.py", "transformation validation"),
        ("test_within_subject_integration.py", "within-subject integration"),
        ("test_data_leakage.py", "data leakage prevention"),
        ("test_train_test_split.py", "train/test split"),
        ("test_transformer_stacking.py", "transformer stacking")
    ]
    
    # Check if test files exist and run them
    results = {}
    for test_file, test_type in test_suites:
        test_path = test_dir / test_file
        if test_path.exists():
            results[test_type] = run_test(str(test_path), test_type)
        else:
            print(f"⚠️  Test file not found: {test_path}")
            results[test_type] = False
    
    # Summary
    print(f"\n{'='*80}")
    print("📊 COMPREHENSIVE INTEGRATION TEST SUMMARY")
    print(f"{'='*80}")
    
    passed_count = 0
    total_count = len(results)
    
    for test_type, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_type.title()}: {status}")
        if passed:
            passed_count += 1
    
    print(f"\nOverall: {passed_count}/{total_count} test suites passed")
    
    if passed_count == total_count:
        print("\n🎉 ALL INTEGRATION TESTS PASSED!")
        print("✅ Unified split system is fully functional")
        print("✅ Transformations are mathematically correct")
        print("✅ Data leakage prevention works correctly")
        print("✅ Train/test splits work properly")
        print("✅ Transformer stacking works correctly")
        print("✅ Integration with Spark is working")
        return True
    else:
        print(f"\n❌ {total_count - passed_count} TEST SUITES FAILED!")
        print("🔧 Please check the test output above for details.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
