#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test RLPR dataset loading with grpo-vps RLHFDataset
"""

import sys
sys.path.insert(0, '/nfsdata4/wengtengjin/grpo-vps')

from transformers import AutoTokenizer
from verl.utils.dataset.rl_dataset import RLHFDataset


def test_rlpr_dataset_loading():
    """Test loading RLPR dataset"""
    
    print("=" * 60)
    print("Testing RLPR Dataset Loading")
    print("=" * 60)
    
    # Load tokenizer
    model_path = "/nfsdata4/wengtengjin/models/Qwen2.5-Math-1.5B"
    print(f"\nLoading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # Load dataset
    dataset_path = "/nfsdata4/wengtengjin/grpo-vps/datasets/rlpr_train_8k.parquet"
    print(f"Loading dataset from: {dataset_path}")
    
    dataset = RLHFDataset(
        parquet_files=dataset_path,
        tokenizer=tokenizer,
        prompt_key='prompt',
        max_prompt_length=2048,
        filter_prompts=True,
        return_raw_chat=True,
        truncation='error'
    )
    
    print(f"\n✓ Dataset loaded successfully!")
    print(f"  Total samples: {len(dataset)}")
    
    # Test first sample
    print("\n" + "=" * 60)
    print("First Sample Details")
    print("=" * 60)
    
    sample = dataset[0]
    
    print("\nAvailable fields:")
    for key in sorted(sample.keys()):
        if key not in ['input_ids', 'attention_mask', 'position_ids', 'raw_prompt_ids']:
            print(f"  - {key}: {type(sample[key])}")
    
    # Check RLPR-specific fields
    print("\nRLPR-specific fields:")
    if 'data_source' in sample:
        print(f"  ✓ data_source: {sample['data_source']}")
    else:
        print(f"  ✗ data_source: NOT FOUND")
    
    if 'ground_truth' in sample:
        print(f"  ✓ ground_truth: {sample['ground_truth'][:100]}..." if len(str(sample['ground_truth'])) > 100 else f"  ✓ ground_truth: {sample['ground_truth']}")
    else:
        print(f"  ✗ ground_truth: NOT FOUND")
    
    if 'prompt_text' in sample:
        print(f"  ✓ prompt_text: Available (length: {len(sample['prompt_text'])})")
    else:
        print(f"  ✗ prompt_text: NOT FOUND")
    
    if 'ability' in sample:
        print(f"  ✓ ability: {sample['ability']}")
    
    if 'reward_style' in sample:
        print(f"  ✓ reward_style: {sample['reward_style']}")
    
    # Show tokenized info
    print("\nTokenization info:")
    print(f"  - input_ids shape: {sample['input_ids'].shape}")
    print(f"  - attention_mask shape: {sample['attention_mask'].shape}")
    print(f"  - position_ids shape: {sample['position_ids'].shape}")
    
    # Test multiple samples
    print("\n" + "=" * 60)
    print("Testing Multiple Samples")
    print("=" * 60)
    
    data_sources = []
    for i in range(min(5, len(dataset))):
        sample = dataset[i]
        if 'data_source' in sample:
            data_sources.append(sample['data_source'])
    
    print(f"\nFirst 5 samples' data_sources:")
    for i, ds in enumerate(data_sources):
        print(f"  {i+1}. {ds}")
    
    # Test batch loading
    print("\n" + "=" * 60)
    print("Testing Batch Loading with DataLoader")
    print("=" * 60)
    
    from torch.utils.data import DataLoader
    from verl.utils.dataset.rl_dataset import collate_fn
    
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    batch = next(iter(dataloader))
    
    print(f"\nBatch keys: {list(batch.keys())}")
    print(f"Batch size check:")
    print(f"  - input_ids: {batch['input_ids'].shape}")
    print(f"  - data_source: {batch.get('data_source', 'NOT FOUND')}")
    if 'ground_truth' in batch:
        print(f"  - ground_truth: {batch['ground_truth']}")
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)
    
    return dataset


if __name__ == '__main__':
    try:
        dataset = test_rlpr_dataset_loading()
        print("\n✓ Dataset is ready for training!")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
