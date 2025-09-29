#!/usr/bin/env python3
"""
Test runner for unified intra-test-train split functionality.

This script runs both unit and integration tests for the unified split system.
"""

import sys
import subprocess
import os
from pathlib import Path

def run_test(test_file: str, test_type: str):
    """Run a specific test file and report results."""
    print(f"\n{'='*60}")
    print(f"🧪 RUNNING {test_type.upper()} TESTS: {test_file}")
    print(f"{'='*60}")
    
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
    """Run all unified split tests."""
    print("🚀 UNIFIED INTRA-TEST-TRAIN SPLIT TEST SUITE")
    print("="*80)
    
    # Get test directory
    test_dir = Path(__file__).parent
    
    # Define test files
    unit_test = test_dir / "test_unified_split_unit.py"
    integration_test = test_dir / "test_unified_intra_split_integration.py"
    
    # Check if test files exist
    if not unit_test.exists():
        print(f"❌ Unit test file not found: {unit_test}")
        return False
    
    if not integration_test.exists():
        print(f"❌ Integration test file not found: {integration_test}")
        return False
    
    # Run tests
    unit_passed = run_test(str(unit_test), "unit")
    integration_passed = run_test(str(integration_test), "integration")
    
    # Summary
    print(f"\n{'='*80}")
    print("📊 TEST SUMMARY")
    print(f"{'='*80}")
    print(f"Unit Tests: {'✅ PASSED' if unit_passed else '❌ FAILED'}")
    print(f"Integration Tests: {'✅ PASSED' if integration_passed else '❌ FAILED'}")
    
    if unit_passed and integration_passed:
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ Unified intra-test-train split system is fully functional!")
        return True
    else:
        print("\n❌ SOME TESTS FAILED!")
        print("🔧 Please check the test output above for details.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
