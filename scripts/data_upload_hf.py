#!/usr/bin/env python3
"""
Script to upload the MentorEval dataset to Hugging Face Hub with stratified splits.

This script:
1. Loads the mentoreval.parquet dataset
2. Creates stratified splits per exercise: benchmark capped per exercise, rest to train
3. Optionally carves out a tiny dev_lite sample from large exercises
4. Uploads the dataset to Hugging Face Hub
"""

import math
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
import argparse
import os
from pathlib import Path

def create_grade_bins(grades, n_bins=5):
    """Create grade bins for stratification."""
    # Use quantile-based binning to handle different grade scales across datasets
    try:
        return pd.qcut(grades, q=n_bins, labels=False, duplicates='drop')
    except ValueError:
        # Fallback to a single bin if quantile cut fails (e.g., too few unique values)
        return pd.Series([0] * len(grades), index=grades.index)

def create_stratification_key_for_group(df, exercise_col, n_bins=5):
    """
    Create a stratification key combining dataset, exercise and grade bins
    for a single (dataset, exercise) group.
    """
    df = df.copy()
    df['grade_bin'] = create_grade_bins(df['grade'], n_bins=n_bins)
    df['stratify_key'] = (
        df['dataset'].astype(str)
        + '_' + df[exercise_col].astype(str)
        + '_' + df['grade_bin'].astype(str)
    )
    return df

def min_required_per_stratum(test_size):
    """
    Compute the minimum examples required in each stratum so both
    train and test get at least one sample.
    """
    # train_size defaults to 1 - test_size in sklearn if not provided
    train_size = 1 - test_size
    return max(
        math.ceil(1 / test_size),
        math.ceil(1 / train_size)
    )

def stratified_split(
    df,
    test_size=0.2,
    random_state=42,
    exercise_col='exercise_set',
    n_bins=5,
    max_test_per_exercise=100,
    dev_lite_threshold=500,
    dev_lite_size=3,
):
    """
    Create stratified train/test split at the exercise level.
    
    We stratify within each (dataset, exercise) group using grade quantile
    bins. For each exercise:
      - The benchmark/test split fraction is capped so at most max_test_per_exercise
        samples go to benchmark.
      - If any stratum in that group has fewer than the minimum samples required
        to place at least one item in both train and test, we keep the whole
        exercise group in train (to avoid leaking a tiny, unrepresentative test slice).
      - For exercises with total n > dev_lite_threshold, we sample dev_lite_size
        examples from the training portion to create a small dev_lite split.
    """
    print(f"Original dataset shape: {df.shape}")
    
    train_parts = []
    test_parts = []
    dev_lite_parts = []
    skipped_exercises = []
    no_test_exercises = []
    
    for (dataset_name, exercise_id), group in df.groupby(['dataset', exercise_col], dropna=False):
        group_size = group.shape[0]
        if group_size == 0:
            continue

        # Cap the fraction so we never allocate more than max_test_per_exercise to benchmark
        effective_test_size = min(test_size, max_test_per_exercise / group_size)
        if effective_test_size <= 0:
            skipped_exercises.append((dataset_name, exercise_id, group_size, "zero effective test size"))
            train_parts.append(group)
            continue

        group_with_keys = create_stratification_key_for_group(group, exercise_col, n_bins=n_bins)
        counts = group_with_keys['stratify_key'].value_counts()
        min_required = min_required_per_stratum(effective_test_size)
        
        if (counts < min_required).any():
            skipped_exercises.append((dataset_name, exercise_id, group_size, f"stratum< {min_required}"))
            # Keep entire exercise in train to avoid poor coverage
            train_parts.append(group)
            continue
        
        train_df, test_df = train_test_split(
            group_with_keys,
            test_size=effective_test_size,
            stratify=group_with_keys['stratify_key'],
            random_state=random_state
        )
        train_clean = train_df.drop(['grade_bin', 'stratify_key'], axis=1)
        test_clean = test_df.drop(['grade_bin', 'stratify_key'], axis=1)

        if len(test_clean) == 0:
            no_test_exercises.append((dataset_name, exercise_id, group_size))
            train_parts.append(train_clean)
            continue

        # Build dev_lite from the training portion for large exercises
        if group_size > dev_lite_threshold and len(train_clean) >= dev_lite_size:
            dev_sample = train_clean.sample(n=dev_lite_size, random_state=random_state)
            train_clean = train_clean.drop(dev_sample.index)
            dev_lite_parts.append(dev_sample)

        train_parts.append(train_clean)
        test_parts.append(test_clean)
    
    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame(columns=df.columns)
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=df.columns)
    dev_lite_df = pd.concat(dev_lite_parts, ignore_index=True) if dev_lite_parts else pd.DataFrame(columns=df.columns)
    
    print(f"\nTrain set shape: {train_df.shape}")
    print(f"Benchmark set shape: {test_df.shape}")
    print(f"Dev-lite set shape: {dev_lite_df.shape}")
    
    if no_test_exercises:
        print("\nExercises ended with 0 benchmark/test samples after stratification:")
        for dataset_name, exercise_id, size in no_test_exercises:
            print(f" - Dataset: {dataset_name}, Exercise: {exercise_id}, n={size}")
    
    # Verify stratification worked at exercise level
    print(f"\nDataset distribution in train set:")
    print(train_df['dataset'].value_counts())
    print(f"\nDataset distribution in benchmark set:")
    print(test_df['dataset'].value_counts())
    if len(dev_lite_df) > 0:
        print(f"\nDataset distribution in dev_lite set:")
        print(dev_lite_df['dataset'].value_counts())
    
    # Report exercises missing from benchmark (skipped or empty benchmark)
    missing_test = skipped_exercises + [(d, e, n, "empty benchmark") for d, e, n in no_test_exercises]
    if missing_test:
        print("\nSummary: exercises not included in benchmark:")
        for dataset_name, exercise_id, size, reason in missing_test:
            print(f" - Dataset: {dataset_name}, Exercise: {exercise_id}, n={size}, reason: {reason}")

    # Summary of benchmark coverage by dataset (unique exercises)
    benchmark_coverage = (
        test_df.groupby('dataset')['exercise_set'].nunique()
        if len(test_df) > 0 else pd.Series(dtype=int)
    )
    # Union of exercises across train+benchmark to avoid double counting
    if len(train_df) + len(test_df) > 0:
        total_coverage = (
            pd.concat([train_df[['dataset', 'exercise_set']], test_df[['dataset', 'exercise_set']]])
            .drop_duplicates()
            .groupby('dataset')['exercise_set']
            .nunique()
        )
    else:
        total_coverage = pd.Series(dtype=int)

    if not benchmark_coverage.empty:
        print("\nBenchmark coverage (unique exercises per dataset):")
        for dataset_name, count in benchmark_coverage.sort_index().items():
            total_ex = total_coverage.get(dataset_name, count)
            print(f" - {dataset_name}: {count} exercises in benchmark out of {total_ex}")
    
    return train_df, test_df, dev_lite_df

def upload_to_huggingface(train_df, test_df, dev_lite_df, repo_name, token=None):
    """Upload the dataset to Hugging Face Hub."""
    print(f"\nCreating dataset splits...")
    
    # Create dataset splits (remove_index=True to avoid __index_level_0__ column)
    dataset_splits = {
        'train': Dataset.from_pandas(train_df, preserve_index=False),
        'benchmark': Dataset.from_pandas(test_df, preserve_index=False)
    }
    if dev_lite_df is not None and len(dev_lite_df) > 0:
        dataset_splits['dev_lite'] = Dataset.from_pandas(dev_lite_df, preserve_index=False)
    
    dataset_dict = DatasetDict(dataset_splits)
    
    print(
        f"Dataset created with {len(dataset_dict['train'])} train samples and "
        f"{len(dataset_dict['benchmark'])} benchmark samples"
    )
    if 'dev_lite' in dataset_dict:
        print(f"Dev-lite samples: {len(dataset_dict['dev_lite'])}")
    
    # Upload to Hub
    print(f"\nUploading to Hugging Face Hub: {repo_name}")
    try:
        # Ensure local data directory exists for permanent storage
        os.makedirs('data', exist_ok=True)

        # Upload with custom data files
        dataset_dict.push_to_hub(
            repo_name,
            token=token,
            private=False
        )
        
        # Now upload the parquet files with custom names
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        
        # Save datasets to temporary parquet files
        train_path = os.path.join('data', 'mentoreval_train.parquet')
        benchmark_path = os.path.join('data', 'mentoreval_benchmark.parquet')
        train_df.to_parquet(train_path, index=False)
        test_df.to_parquet(benchmark_path, index=False)
        if dev_lite_df is not None and len(dev_lite_df) > 0:
            dev_lite_path = os.path.join('data', 'mentoreval_dev_lite.parquet')
            dev_lite_df.to_parquet(dev_lite_path, index=False)
        
        # Upload the custom named files to data/ folder
        api.upload_file(
            path_or_fileobj=train_path,
            path_in_repo='data/mentoreval_train.parquet',
            repo_id=repo_name,
            repo_type='dataset'
        )
        api.upload_file(
            path_or_fileobj=benchmark_path,
            path_in_repo='data/mentoreval_benchmark.parquet',
            repo_id=repo_name,
            repo_type='dataset'
        )
        if dev_lite_df is not None and len(dev_lite_df) > 0:
            api.upload_file(
                path_or_fileobj=dev_lite_path,
                path_in_repo='data/mentoreval_dev_lite.parquet',
                repo_id=repo_name,
                repo_type='dataset'
            )
        
        # Upload README.md from data folder to root
        readme_path = 'data/README.md'
        if os.path.exists(readme_path):
            api.upload_file(
                path_or_fileobj=readme_path,
                path_in_repo='README.md',
                repo_id=repo_name,
                repo_type='dataset'
            )
            print("✅ Uploaded README.md to root")
        
        print(f"✅ Successfully uploaded dataset to {repo_name}")
    except Exception as e:
        print(f"❌ Error uploading dataset: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description='Upload MentorEval dataset to Hugging Face Hub')
    parser.add_argument('--data_path', type=str, default='data/mentoreval.parquet',
                       help='Path to the mentoreval.parquet file')
    parser.add_argument('--repo_name', type=str, default='alvaro-francisco-gil/mentor-eval',
                       help='Hugging Face repository name')
    parser.add_argument('--test_size', type=float, default=0.8,
                       help='Proportion of data for test set (default: 0.8, capped per exercise)')
    parser.add_argument('--max_test_per_exercise', type=int, default=50,
                       help='Maximum number of benchmark/test samples per exercise (default: 50)')
    parser.add_argument('--dev_lite_threshold', type=int, default=500,
                       help='Exercises with total samples above this create a dev_lite sample (default: 500)')
    parser.add_argument('--dev_lite_size', type=int, default=3,
                       help='Number of samples to pull from train for dev_lite when eligible (default: 3)')
    parser.add_argument('--random_state', type=int, default=42,
                       help='Random state for reproducibility (default: 42)')
    parser.add_argument('--token', type=str, default=None,
                       help='Hugging Face token (if not set, will use cached token)')
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Data file not found: {args.data_path}")
    
    print("Loading dataset...")
    df = pd.read_parquet(args.data_path)
    
    print("Creating stratified splits...")
    train_df, test_df, dev_lite_df = stratified_split(
        df, 
        test_size=args.test_size, 
        random_state=args.random_state,
        max_test_per_exercise=args.max_test_per_exercise,
        dev_lite_threshold=args.dev_lite_threshold,
        dev_lite_size=args.dev_lite_size,
    )
    
    print("Uploading to Hugging Face Hub...")
    upload_to_huggingface(
        train_df, 
        test_df, 
        dev_lite_df,
        args.repo_name, 
        token=args.token
    )
    
    print("\n🎉 Dataset upload completed successfully!")

if __name__ == "__main__":
    main()
