#!/usr/bin/env python3
"""
Comprehensive test runner for EEG PySpark Pipeline.

This script runs all available tests including:
- Transformer tests (dummy, minmax, normalizer, etc.)
- Train/test split functionality tests
- Data leakage prevention tests
- Configuration integration tests

Usage:
    python3 run_all_tests.py [--verbose] [--test-pattern PATTERN]
"""

import subprocess
import sys
import time
import argparse
import os
from pathlib import Path
from typing import List, Tuple, Optional
import re


class TestRunner:
    """Test runner for EEG PySpark Pipeline tests."""
    
    def __init__(self, verbose: bool = False, test_pattern: Optional[str] = None):
        """
        Initialize the test runner.
        
        Args:
            verbose: Enable verbose output
            test_pattern: Optional regex pattern to filter test files
        """
        self.verbose = verbose
        self.test_pattern = test_pattern
        self.passed_tests = []
        self.failed_tests = []
        self.skipped_tests = []
        
        # Base directory for tests
        self.base_dir = Path(__file__).parent
        self.etl_tests_dir = self.base_dir / "eeg_spark_etl" / "tests"
        self.root_tests_dir = self.base_dir / "tests"
        
    def print_header(self, title: str):
        """Print a formatted header."""
        print("\n" + "=" * 80)
        print(f"🧪 {title}")
        print("=" * 80)
        
    def print_section(self, title: str):
        """Print a formatted section header."""
        print(f"\n📋 {title}")
        print("-" * 60)
        
    def should_run_test(self, test_file: str) -> bool:
        """Check if a test should be run based on the pattern filter."""
        if not self.test_pattern:
            return True
        return bool(re.search(self.test_pattern, test_file))
        
    def run_single_test(self, test_file: Path, description: str = "") -> bool:
        """
        Run a single test file.
        
        Args:
            test_file: Path to the test file
            description: Optional description of the test
            
        Returns:
            True if test passed, False otherwise
        """
        test_name = test_file.name
        
        if not self.should_run_test(test_name):
            print(f"⏭️  Skipping {test_name} (pattern filter)")
            self.skipped_tests.append((test_name, "Pattern filter"))
            return True
            
        if not test_file.exists():
            print(f"❌ Test file not found: {test_file}")
            self.failed_tests.append((test_name, "File not found"))
            return False
            
        print(f"🔄 Running {test_name}")
        if description:
            print(f"   📝 {description}")
            
        start_time = time.time()
        
        try:
            # Set up environment for proper imports
            env = dict(os.environ)
            env['PYTHONPATH'] = str(self.base_dir.parent)  # Add parent directory to Python path

            # Run the test
            result = subprocess.run(
                [sys.executable, str(test_file)],
                capture_output=not self.verbose,
                text=True,
                cwd=self.base_dir,
                env=env,
                timeout=300  # 5 minute timeout per test
            )
            
            duration = time.time() - start_time
            
            if result.returncode == 0:
                print(f"✅ {test_name} passed ({duration:.2f}s)")
                self.passed_tests.append((test_name, duration))
                return True
            else:
                print(f"❌ {test_name} failed ({duration:.2f}s)")
                if not self.verbose and result.stderr:
                    print(f"   Error: {result.stderr.strip()}")
                self.failed_tests.append((test_name, f"Exit code {result.returncode}"))
                return False
                
        except subprocess.TimeoutExpired:
            print(f"⏰ {test_name} timed out (>5 minutes)")
            self.failed_tests.append((test_name, "Timeout"))
            return False
        except Exception as e:
            print(f"💥 {test_name} crashed: {e}")
            self.failed_tests.append((test_name, str(e)))
            return False
            
    def run_transformer_tests(self) -> List[bool]:
        """Run all transformer-specific tests."""
        self.print_section("Transformer Tests")
        
        transformer_tests = [
            ("test_dummy_transformer.py", "Dummy transformer (+1) with train/test split"),
            ("test_minmax_transformer.py", "MinMax scaler transformer"),
            ("test_normalizer_transformer.py", "Normalizer transformer"),
            ("test_robust_scaler_transformer.py", "Robust scaler transformer"),
            ("test_transformers.py", "General transformer functionality"),
            ("test_transformer_stacking.py", "Multiple transformer pipeline"),
        ]
        
        results = []
        for test_file, description in transformer_tests:
            test_path = self.etl_tests_dir / test_file
            results.append(self.run_single_test(test_path, description))
            
        return results
        
    def run_split_tests(self) -> List[bool]:
        """Run train/test split functionality tests."""
        self.print_section("Train/Test Split Tests")
        
        split_tests = [
            ("test_train_test_split.py", "Train/test split manager functionality"),
            ("test_dummy_split_functionality.py", "Dummy transformer split behavior"),
            ("test_data_leakage.py", "Data leakage prevention"),
        ]
        
        results = []
        for test_file, description in split_tests:
            test_path = self.etl_tests_dir / test_file
            results.append(self.run_single_test(test_path, description))
            
        return results
        
    def run_utility_tests(self) -> List[bool]:
        """Run utility and validation tests."""
        self.print_section("Utility Tests")
        
        utility_tests = [
            ("test_duplicate_check.py", "Duplicate detection functionality"),
        ]
        
        results = []
        for test_file, description in utility_tests:
            test_path = self.etl_tests_dir / test_file
            results.append(self.run_single_test(test_path, description))
            
        return results
        
    def run_root_tests(self) -> List[bool]:
        """Run tests in the root tests directory."""
        self.print_section("Root Level Tests")
        
        results = []
        if self.root_tests_dir.exists():
            for test_file in self.root_tests_dir.glob("test_*.py"):
                results.append(self.run_single_test(test_file, "Root level test"))
        else:
            print("📝 No root level tests directory found")
            
        return results
        
    def run_config_integration_tests(self) -> List[bool]:
        """Run configuration integration tests."""
        self.print_section("Configuration Integration Tests")

        # Check if our integration test exists
        integration_test = self.base_dir.parent / "test_unified_config_integration.py"

        results = []
        if integration_test.exists():
            # Run from parent directory so config paths work correctly
            original_cwd = self.base_dir
            try:
                # Temporarily change working directory for this test
                test_result = self._run_integration_test(integration_test)
                results.append(test_result)
            finally:
                pass  # Working directory will be reset by subprocess
        else:
            print("📝 No configuration integration tests found")

        return results

    def _run_integration_test(self, test_file: Path) -> bool:
        """Run integration test from the correct working directory."""
        test_name = test_file.name

        if not self.should_run_test(test_name):
            print(f"⏭️  Skipping {test_name} (pattern filter)")
            self.skipped_tests.append((test_name, "Pattern filter"))
            return True

        print(f"🔄 Running {test_name}")
        print(f"   📝 UnifiedConfigHandler integration test")

        start_time = time.time()

        try:
            # Set up environment for proper imports
            env = dict(os.environ)
            env['PYTHONPATH'] = str(self.base_dir.parent)

            # Run from parent directory so config paths work
            result = subprocess.run(
                [sys.executable, str(test_file)],
                capture_output=not self.verbose,
                text=True,
                cwd=self.base_dir.parent,  # Run from parent directory
                env=env,
                timeout=300
            )

            duration = time.time() - start_time

            if result.returncode == 0:
                print(f"✅ {test_name} passed ({duration:.2f}s)")
                self.passed_tests.append((test_name, duration))
                return True
            else:
                print(f"❌ {test_name} failed ({duration:.2f}s)")
                if not self.verbose and result.stderr:
                    print(f"   Error: {result.stderr.strip()}")
                self.failed_tests.append((test_name, f"Exit code {result.returncode}"))
                return False

        except subprocess.TimeoutExpired:
            print(f"⏰ {test_name} timed out (>5 minutes)")
            self.failed_tests.append((test_name, "Timeout"))
            return False
        except Exception as e:
            print(f"💥 {test_name} crashed: {e}")
            self.failed_tests.append((test_name, str(e)))
            return False
        
    def print_summary(self):
        """Print a comprehensive test summary."""
        self.print_header("Test Summary")
        
        total_tests = len(self.passed_tests) + len(self.failed_tests) + len(self.skipped_tests)
        
        print(f"📊 Total Tests: {total_tests}")
        print(f"✅ Passed: {len(self.passed_tests)}")
        print(f"❌ Failed: {len(self.failed_tests)}")
        print(f"⏭️  Skipped: {len(self.skipped_tests)}")
        
        if self.passed_tests:
            print(f"\n✅ Passed Tests ({len(self.passed_tests)}):")
            for test_name, duration in self.passed_tests:
                print(f"   • {test_name} ({duration:.2f}s)")
                
        if self.failed_tests:
            print(f"\n❌ Failed Tests ({len(self.failed_tests)}):")
            for test_name, reason in self.failed_tests:
                print(f"   • {test_name}: {reason}")
                
        if self.skipped_tests:
            print(f"\n⏭️  Skipped Tests ({len(self.skipped_tests)}):")
            for test_name, reason in self.skipped_tests:
                print(f"   • {test_name}: {reason}")
                
        # Overall result
        if self.failed_tests:
            print(f"\n🔴 OVERALL RESULT: FAILED ({len(self.failed_tests)} failures)")
            return False
        else:
            print(f"\n🟢 OVERALL RESULT: PASSED (All tests successful)")
            return True
            
    def run_all_tests(self) -> bool:
        """
        Run all available tests.
        
        Returns:
            True if all tests passed, False otherwise
        """
        self.print_header("EEG PySpark Pipeline Test Suite")
        
        print(f"🔍 Test Pattern Filter: {self.test_pattern or 'None (all tests)'}")
        print(f"📁 Base Directory: {self.base_dir}")
        print(f"📁 ETL Tests Directory: {self.etl_tests_dir}")
        print(f"📁 Root Tests Directory: {self.root_tests_dir}")
        
        start_time = time.time()
        
        # Run all test categories
        all_results = []
        all_results.extend(self.run_transformer_tests())
        all_results.extend(self.run_split_tests())
        all_results.extend(self.run_utility_tests())
        all_results.extend(self.run_root_tests())
        all_results.extend(self.run_config_integration_tests())
        
        total_duration = time.time() - start_time
        
        # Print summary
        success = self.print_summary()
        
        print(f"\n⏱️  Total Duration: {total_duration:.2f} seconds")
        
        return success


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run all tests for EEG PySpark Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python3 run_all_tests.py                    # Run all tests
    python3 run_all_tests.py --verbose          # Run with verbose output
    python3 run_all_tests.py --test-pattern dummy  # Run only tests matching 'dummy'
    python3 run_all_tests.py --test-pattern "transformer|split"  # Run transformer and split tests
        """
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output (show test stdout/stderr)"
    )
    
    parser.add_argument(
        "--test-pattern", "-p",
        type=str,
        help="Regex pattern to filter test files (e.g., 'dummy', 'transformer.*split')"
    )
    
    args = parser.parse_args()
    
    # Create and run test runner
    runner = TestRunner(verbose=args.verbose, test_pattern=args.test_pattern)
    success = runner.run_all_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
