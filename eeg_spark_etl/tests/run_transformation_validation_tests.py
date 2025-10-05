#!/usr/bin/env python3
"""
Test runner for transformation validation integration tests.

This script runs the transformation validation tests that compare our pipeline
transformations against direct sklearn implementations to ensure mathematical
correctness and consistency.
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
    """Run transformation validation tests."""
    print("🚀 TRANSFORMATION VALIDATION TEST SUITE")
    print("="*80)
    print("Comparing pipeline transformations against sklearn implementations")
    print("="*80)
    
    # Get test directory
    test_dir = Path(__file__).parent
    
    # Define test files
    transformation_validation_test = test_dir / "test_transformation_validation_integration.py"
    
    # Check if test files exist
    if not transformation_validation_test.exists():
        print(f"❌ Transformation validation test file not found: {transformation_validation_test}")
        return False
    
    # Run tests
    validation_passed = run_test(str(transformation_validation_test), "transformation validation")
    
    # Summary
    print(f"\n{'='*80}")
    print("📊 TRANSFORMATION VALIDATION TEST SUMMARY")
    print(f"{'='*80}")
    print(f"Transformation Validation Tests: {'✅ PASSED' if validation_passed else '❌ FAILED'}")
    
    if validation_passed:
        print("\n🎉 ALL TRANSFORMATION VALIDATION TESTS PASSED!")
        print("✅ Pipeline transformations are mathematically correct")
        print("✅ MinMax scaling produces identical results to sklearn")
        print("✅ PCA transformation produces equivalent results to sklearn")
        print("✅ Combined transformations work correctly")
        print("✅ Statistical properties are maintained")
        return True
    else:
        print("\n❌ SOME TRANSFORMATION VALIDATION TESTS FAILED!")
        print("🔧 Please check the test output above for details.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
