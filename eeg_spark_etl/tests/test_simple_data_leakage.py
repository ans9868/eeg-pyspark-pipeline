#!/usr/bin/env python3
"""
Simple test to demonstrate data leakage advantage concept.

This creates a scenario where:
- "All together" sees all data and can learn optimal transformation
- "Within subject" only sees train data and learns suboptimal transformation
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

def create_artificial_data():
    """
    Create data where optimal transformation depends on seeing all data.
    
    Strategy:
    - Train data: features [1,2,3,4,5] -> optimal transformation is +1
    - Test data: features [0,1,2,3,4] -> optimal transformation is +2
    - "All together" can learn both patterns
    - "Within subject" only learns train pattern
    """
    print("🎯 Creating artificial data for data leakage demonstration...")
    
    # Create train data (features that benefit from +1 transformation)
    train_data = []
    for subject in range(4):  # 4 subjects
        for epoch in range(8):  # 8 train epochs per subject
            features = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
            # Add some noise to make it realistic
            features += np.random.normal(0, 0.1, 5)
            train_data.append({
                'subject': f'sub-{subject:03d}',
                'epoch': epoch,
                'features': features,
                'label': 1 if subject % 2 == 0 else 0,  # Binary classification
                'is_train': True
            })
    
    # Create test data (features that benefit from +2 transformation)
    test_data = []
    for subject in range(4):  # Same 4 subjects
        for epoch in range(8, 10):  # 2 test epochs per subject
            features = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
            # Add some noise to make it realistic
            features += np.random.normal(0, 0.1, 5)
            test_data.append({
                'subject': f'sub-{subject:03d}',
                'epoch': epoch,
                'features': features,
                'label': 1 if subject % 2 == 0 else 0,
                'is_train': False
            })
    
    # Combine all data
    all_data = train_data + test_data
    df = pd.DataFrame(all_data)
    
    print(f"📊 Created data: {len(df)} rows")
    print(f"   Train samples: {len(train_data)} (features ~[1,2,3,4,5])")
    print(f"   Test samples: {len(test_data)} (features ~[0,1,2,3,4])")
    
    return df

def optimal_transformation_strategy(df):
    """
    Simulate "All Together" strategy with data leakage advantage.
    This transformer can see all data and learn optimal transformation.
    """
    print("\n🎯 OPTIMAL TRANSFORMATION STRATEGY (Data Leakage Advantage)")
    print("-" * 60)
    
    # Extract features and labels
    X = np.array([row for row in df['features']])
    y = df['label'].values
    is_train = df['is_train'].values
    
    # Apply optimal transformation based on train/test status
    X_transformed = X.copy()
    for i, (features, train_status) in enumerate(zip(X, is_train)):
        if train_status:  # Train data
            X_transformed[i] = features + 1.0  # Optimal for [1,2,3,4,5]
        else:  # Test data
            X_transformed[i] = features + 2.0  # Optimal for [0,1,2,3,4]
    
    print(f"✅ Applied optimal transformation:")
    print(f"   Train data: +1 (optimal for [1,2,3,4,5])")
    print(f"   Test data: +2 (optimal for [0,1,2,3,4])")
    
    # Split into train and test
    train_mask = is_train
    X_train = X_transformed[train_mask]
    y_train = y[train_mask]
    X_test = X_transformed[~train_mask]
    y_test = y[~train_mask]
    
    print(f"📊 Data split: {len(X_train)} train, {len(X_test)} test")
    
    # Train model
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    
    print(f"📈 Results:")
    print(f"   Train Accuracy: {train_acc:.3f}")
    print(f"   Test Accuracy:  {test_acc:.3f}")
    print(f"   Gap: {train_acc - test_acc:+.3f}")
    
    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'gap': train_acc - test_acc,
        'strategy': 'optimal'
    }

def suboptimal_transformation_strategy(df):
    """
    Simulate "Within Subject" strategy with proper generalization.
    This transformer only sees train data and learns suboptimal transformation.
    """
    print("\n🎯 SUBOPTIMAL TRANSFORMATION STRATEGY (Proper Generalization)")
    print("-" * 60)
    
    # Extract features and labels
    X = np.array([row for row in df['features']])
    y = df['label'].values
    is_train = df['is_train'].values
    
    # Apply suboptimal transformation (learned only from train data)
    X_transformed = X.copy()
    for i, (features, train_status) in enumerate(zip(X, is_train)):
        # Always apply +1 (learned from train data only)
        X_transformed[i] = features + 1.0
    
    print(f"✅ Applied suboptimal transformation:")
    print(f"   All data: +1 (learned from train data only)")
    print(f"   Note: This is suboptimal for test data [0,1,2,3,4]")
    
    # Split into train and test
    train_mask = is_train
    X_train = X_transformed[train_mask]
    y_train = y[train_mask]
    X_test = X_transformed[~train_mask]
    y_test = y[~train_mask]
    
    print(f"📊 Data split: {len(X_train)} train, {len(X_test)} test")
    
    # Train model
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    
    print(f"📈 Results:")
    print(f"   Train Accuracy: {train_acc:.3f}")
    print(f"   Test Accuracy:  {test_acc:.3f}")
    print(f"   Gap: {train_acc - test_acc:+.3f}")
    
    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'gap': train_acc - test_acc,
        'strategy': 'suboptimal'
    }

def main():
    """Run the data leakage advantage demonstration"""
    print("🚀 DATA LEAKAGE ADVANTAGE DEMONSTRATION")
    print("="*80)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create artificial data
    df = create_artificial_data()
    
    # Test optimal strategy (data leakage advantage)
    optimal_results = optimal_transformation_strategy(df)
    
    # Test suboptimal strategy (proper generalization)
    suboptimal_results = suboptimal_transformation_strategy(df)
    
    # Compare results
    print("\n" + "="*80)
    print("📊 STRATEGY COMPARISON")
    print("="*80)
    
    print(f"Optimal Strategy (Data Leakage):")
    print(f"   Train Accuracy: {optimal_results['train_acc']:.3f}")
    print(f"   Test Accuracy:  {optimal_results['test_acc']:.3f}")
    print(f"   Gap: {optimal_results['gap']:+.3f}")
    
    print(f"\nSuboptimal Strategy (Proper Generalization):")
    print(f"   Train Accuracy: {suboptimal_results['train_acc']:.3f}")
    print(f"   Test Accuracy:  {suboptimal_results['test_acc']:.3f}")
    print(f"   Gap: {suboptimal_results['gap']:+.3f}")
    
    # Calculate differences
    train_diff = optimal_results['train_acc'] - suboptimal_results['train_acc']
    test_diff = optimal_results['test_acc'] - suboptimal_results['test_acc']
    
    print(f"\n🎯 Performance Difference:")
    print(f"   Train Accuracy Difference: {train_diff:+.3f}")
    print(f"   Test Accuracy Difference:  {test_diff:+.3f}")
    
    if test_diff > 0:
        print(f"\n✅ SUCCESS: Optimal strategy shows {test_diff:.3f} advantage on test data!")
        print(f"   This demonstrates the data leakage advantage.")
        print(f"   The 'all together' strategy can learn from all data.")
    else:
        print(f"\n❌ UNEXPECTED: Suboptimal strategy performed better.")
        print(f"   This suggests our test design needs adjustment.")
    
    # Summary
    print(f"\n📋 SUMMARY:")
    print(f"   This test demonstrates how data leakage can provide an advantage.")
    print(f"   In real scenarios, this advantage comes at the cost of:")
    print(f"   - Overfitting to the specific dataset")
    print(f"   - Poor generalization to new data")
    print(f"   - Unrealistic performance estimates")

if __name__ == "__main__":
    main()
