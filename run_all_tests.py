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
    
    def __init__(self, verbose: bool = False, test_pattern: Optional[str] = None,
                 suite: str = 'all', test_file: Optional[str] = None,
                 markers: Optional[str] = None, coverage: bool = False, live: bool = False):
        """
        Initialize the test runner.
        
        Args:
            verbose: Enable verbose output
            test_pattern: Optional regex pattern to filter test files
            suite: Test suite to run (unit, integration, spark, transformers, data_io, slow, all)
            test_file: Run specific test file
            markers: Pytest markers to filter tests (not implemented yet)
            coverage: Generate coverage report (not implemented yet)
            live: Show live test output (stream results in real-time)
        """
        self.verbose = verbose
        self.test_pattern = test_pattern
        self.suite = suite
        self.test_file = test_file
        self.markers = markers
        self.coverage = coverage
        self.live = live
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
        print(f"   ⏱️  Started at: {time.strftime('%H:%M:%S')}")
            
        start_time = time.time()
        
        try:
            # Set up environment for proper imports
            env = dict(os.environ)
            env['PYTHONPATH'] = str(self.base_dir.parent)  # Add parent directory to Python path
            
            # Add Spark Python path to PYTHONPATH for PySpark imports
            if 'PYTHONPATH' in os.environ:
                env['PYTHONPATH'] = os.environ['PYTHONPATH'] + ':' + str(self.base_dir.parent)
            else:
                env['PYTHONPATH'] = str(self.base_dir.parent)

            # Run the test
            if self.live:
                # Live mode: show output in real-time
                result = subprocess.run(
                    [sys.executable, str(test_file)],
                    cwd=self.base_dir,
                    env=env,
                    timeout=300  # 5 minute timeout per test
                )
            else:
                # Normal mode: capture output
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
                print(f"   ⏱️  Completed at: {time.strftime('%H:%M:%S')}")
                self.passed_tests.append((test_name, duration))
                return True
            else:
                print(f"❌ {test_name} failed ({duration:.2f}s)")
                print(f"   ⏱️  Failed at: {time.strftime('%H:%M:%S')}")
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
            ("test_fingerprinting_labels.py", "Fingerprinting vs Classification label encoding"),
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
            ("test_within_subject_split.py", "Within-subject split unit tests"),
            ("test_within_subject_integration.py", "Within-subject split integration tests"),
            ("test_unified_split_unit.py", "Unified intra-test-train split unit tests"),
            ("test_unified_intra_split_integration.py", "Unified intra-test-train split integration tests"),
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

    def run_unified_split_tests(self) -> List[bool]:
        """Run unified intra-test-train split tests."""
        self.print_section("Unified Intra-Test-Train Split Tests")
        
        unified_split_tests = [
            ("test_unified_split_unit.py", "Unified split unit tests (split methods, edge cases)"),
            ("test_unified_intra_split_integration.py", "Unified split integration tests (end-to-end pipeline)"),
            ("run_unified_split_tests.py", "Unified split test runner (comprehensive validation)"),
        ]
        
        results = []
        for test_file, description in unified_split_tests:
            test_path = self.etl_tests_dir / test_file
            results.append(self.run_single_test(test_path, description))
            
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
            
            # Add Spark Python path to PYTHONPATH for PySpark imports
            if 'PYTHONPATH' in os.environ:
                env['PYTHONPATH'] = os.environ['PYTHONPATH'] + ':' + str(self.base_dir.parent)
            else:
                raise ValueError("PYTHONPATH is not set")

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
        
    def _categorize_test(self, test_name: str) -> str:
        """Categorize test based on filename (hardcoded mapping)."""
        # Unit Tests - individual transformer components
        unit_tests = [
            'test_dummy_transformer.py',
            'test_minmax_transformer.py', 
            'test_normalizer_transformer.py',
            'test_robust_scaler_transformer.py',
            'test_log1p_transformer.py',
            'test_standard_scaler_transformer.py',
            'test_standard_scaler.py',
            'test_fingerprinting_labels.py'
        ]
        
        # Integration Tests - component interactions
        integration_tests = [
            'test_transformers.py',
            'test_transformer_stacking.py',
            'test_data_io.py',
            'test_duplicate_check.py'
        ]
        
        # Data Pipeline Tests - end-to-end data processing
        pipeline_tests = [
            'test_train_test_split.py',
            'test_dummy_split_functionality.py',
            'test_data_leakage.py',
            'test_within_subject_split.py',
            'test_within_subject_integration.py',
            'test_unified_split_unit.py',
            'test_unified_intra_split_integration.py'
        ]
        
        if test_name in unit_tests:
            return 'Unit Tests'
        elif test_name in integration_tests:
            return 'Integration Tests'
        elif test_name in pipeline_tests:
            return 'Data Pipeline Tests'
        else:
            return 'Other Tests'
    
    def _display_categorized_tests(self):
        """Display passed tests organized by category."""
        # Group tests by category
        categories = {}
        for test_name, duration in self.passed_tests:
            category = self._categorize_test(test_name)
            if category not in categories:
                categories[category] = []
            categories[category].append((test_name, duration))
        
        # Display by category
        print(f"\n✅ Passed Tests ({len(self.passed_tests)}):")
        
        for category, tests in categories.items():
            print(f"\n   📋 {category} ({len(tests)}):")
            for test_name, duration in tests:
                print(f"      • {test_name} ({duration:.2f}s)")

    def _display_categorized_failed_tests(self):
        """Display failed tests organized by category."""
        # Group tests by category
        categories = {}
        for test_name, reason in self.failed_tests:
            category = self._categorize_test(test_name)
            if category not in categories:
                categories[category] = []
            categories[category].append((test_name, reason))
        
        # Display by category
        print(f"\n❌ Failed Tests ({len(self.failed_tests)}):")
        
        for category, tests in categories.items():
            print(f"\n   📋 {category} ({len(tests)}):")
            for test_name, reason in tests:
                print(f"      • {test_name}: {reason}")

    def print_summary(self):
        """Print a comprehensive test summary."""
        self.print_header("Test Summary")
        
        total_tests = len(self.passed_tests) + len(self.failed_tests) + len(self.skipped_tests)
        
        print(f"📊 Total Tests: {total_tests}")
        print(f"✅ Passed: {len(self.passed_tests)}")
        print(f"❌ Failed: {len(self.failed_tests)}")
        print(f"⏭️  Skipped: {len(self.skipped_tests)}")
        
        if self.passed_tests:
            self._display_categorized_tests()
                
        if self.failed_tests:
            self._display_categorized_failed_tests()
                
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
        print(f"🎯 Test Suite: {self.suite}")
        if self.test_file:
            print(f"📄 Specific Test File: {self.test_file}")
        print(f"📁 Base Directory: {self.base_dir}")
        print(f"📁 ETL Tests Directory: {self.etl_tests_dir}")
        print(f"📁 Root Tests Directory: {self.root_tests_dir}")
        
        start_time = time.time()
        
        # Handle specific test file
        if self.test_file:
            return self.run_specific_test_file(self.test_file)
        
        # Run tests based on suite
        all_results = []
        
        if self.suite in ['all', 'transformers']:
            all_results.extend(self.run_transformer_tests())
        
        if self.suite in ['all', 'integration']:
            all_results.extend(self.run_split_tests())
        
        if self.suite in ['all', 'unit']:
            all_results.extend(self.run_utility_tests())
        
        if self.suite in ['all', 'spark', 'data_io']:
            all_results.extend(self.run_root_tests())
        
        if self.suite in ['all', 'integration']:
            all_results.extend(self.run_config_integration_tests())
        
        if self.suite in ['all', 'unified_split']:
            all_results.extend(self.run_unified_split_tests())
        
        total_duration = time.time() - start_time
        
        # Print summary
        success = self.print_summary()
        
        print(f"\n⏱️  Total Duration: {total_duration:.2f} seconds")
        
        return success
    
    def run_specific_test_file(self, test_file: str) -> bool:
        """
        Run a specific test file.
        
        Args:
            test_file: Path to the test file to run
            
        Returns:
            True if test passed, False otherwise
        """
        self.print_header(f"Running Specific Test File: {test_file}")
        
        # Convert relative path to absolute if needed
        if not os.path.isabs(test_file):
            test_file = os.path.join(self.base_dir, test_file)
        
        if not os.path.exists(test_file):
            print(f"❌ Test file not found: {test_file}")
            return False
        
        print(f"📄 Running test file: {test_file}")
        
        start_time = time.time()
        
        # Run the specific test file
        result = self.run_single_test(Path(test_file))
        
        duration = time.time() - start_time
        
        if result:
            print(f"✅ Test file passed in {duration:.2f} seconds")
            self.passed_tests.append(test_file)
        else:
            print(f"❌ Test file failed in {duration:.2f} seconds")
            self.failed_tests.append(test_file)
        
        return result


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
    python3 run_all_tests.py --suite transformers  # Run only transformer tests
    python3 run_all_tests.py --suite unit        # Run only unit tests
    python3 run_all_tests.py --suite unified_split  # Run unified intra-test-train split tests
    python3 run_all_tests.py --test-file tests/test_transformers.py  # Run specific test file
    python3 run_all_tests.py --live              # Show live test output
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
    
    # Container script compatibility arguments
    parser.add_argument(
        "--suite", "-s",
        choices=['unit', 'integration', 'spark', 'transformers', 'data_io', 'slow', 'unified_split', 'all'],
        default='all',
        help="Test suite to run (default: all)"
    )
    
    parser.add_argument(
        "--test-file", "-f",
        type=str,
        help="Run specific test file"
    )
    
    parser.add_argument(
        "--markers", "-m",
        type=str,
        help="Pytest markers to filter tests (not implemented yet)"
    )
    
    parser.add_argument(
        "--coverage", "-c",
        action="store_true",
        help="Generate coverage report (not implemented yet)"
    )

    parser.add_argument(
        "--live", "-l",
        action="store_true",
        help="Show live test output (stream results in real-time)"
    )

    
    
    args = parser.parse_args()
    
    # Create and run test runner
    runner = TestRunner(
        verbose=args.verbose,
        test_pattern=args.test_pattern,
        suite=args.suite,
        test_file=args.test_file,
        markers=args.markers,
        coverage=args.coverage,
        live=args.live
    )
    success = runner.run_all_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
