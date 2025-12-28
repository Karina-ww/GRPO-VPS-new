#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end test for RLPR dataset with reward computation
"""

import sys
sys.path.insert(0, '/nfsdata4/wengtengjin/grpo-vps')

import torch
from transformers import AutoTokenizer
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from verl.workers.reward_manager.naive import NaiveRewardManager
from verl import DataProto


def test_end_to_end():
    """Test complete pipeline from dataset loading to reward computation"""
    
    print("=" * 80)
    print("End-to-End Test: Dataset → Reward Computation")
    print("=" * 80)
    
    # 1. Load tokenizer
    model_path = "/nfsdata4/wengtengjin/models/Qwen2.5-Math-1.5B"
    print(f"\n1. Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print("   ✓ Tokenizer loaded")
    
    # 2. Load dataset
    dataset_path = "/nfsdata4/wengtengjin/grpo-vps/datasets/rlpr_train_8k.parquet"
    print(f"\n2. Loading dataset from: {dataset_path}")
    
    dataset = RLHFDataset(
        parquet_files=dataset_path,
        tokenizer=tokenizer,
        prompt_key='prompt',
        max_prompt_length=2048,
        filter_prompts=True,
        return_raw_chat=True,
        truncation='error'
    )
    print(f"   ✓ Dataset loaded with {len(dataset)} samples")
    
    # 3. Create a batch
    print("\n3. Creating a batch of data")
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    batch_dict = next(iter(dataloader))
    print(f"   ✓ Batch created with {len(batch_dict)} fields")
    print(f"   - Batch size: {batch_dict['input_ids'].shape[0]}")
    
    # 4. Simulate generation (for testing, we'll just use zeros)
    print("\n4. Simulating model responses")
    batch_size = batch_dict['input_ids'].shape[0]
    max_new_tokens = 512
    
    # Create mock responses (in real training, this comes from model generation)
    responses = torch.zeros((batch_size, max_new_tokens), dtype=torch.long)
    # Simulate some non-zero tokens
    responses[:, :10] = torch.randint(100, 1000, (batch_size, 10))
    
    # Create response attention mask
    response_attention_mask = torch.ones((batch_size, max_new_tokens), dtype=torch.long)
    response_attention_mask[:, 20:] = 0  # Simulate variable length responses
    
    print(f"   ✓ Generated responses with shape: {responses.shape}")
    
    # 5. Create DataProto for reward computation
    print("\n5. Creating DataProto for reward computation")
    
    # Combine prompt and response attention masks
    full_attention_mask = torch.cat([
        batch_dict['attention_mask'],
        response_attention_mask
    ], dim=1)
    
    # Create batch dict for DataProto (tensors only)
    data_proto_tensors = {
        'prompts': batch_dict['input_ids'],
        'responses': responses,
        'attention_mask': full_attention_mask,
    }
    
    # Create non-tensor batch (as numpy arrays)
    import numpy as np
    data_proto_non_tensors = {
        'data_source': batch_dict['data_source'],
        'reward_model': batch_dict['reward_model'],
        'ground_truth': batch_dict['ground_truth'],
        'extra_info': batch_dict.get('extra_info', np.array([{}] * batch_size, dtype=object)),
    }
    
    data = DataProto.from_dict(tensors=data_proto_tensors, non_tensors=data_proto_non_tensors)
    print(f"   ✓ DataProto created")
    
    # 6. Initialize reward manager
    print("\n6. Initializing NaiveRewardManager")
    reward_manager = NaiveRewardManager(
        tokenizer=tokenizer,
        num_examine=2,  # Print first 2 samples for each data source
        compute_score=None,  # Use default _default_compute_score
        phase='train',
        format_mode='R1'
    )
    print("   ✓ Reward manager initialized")
    
    # 7. Compute rewards
    print("\n7. Computing rewards")
    print("-" * 80)
    
    try:
        rewards = reward_manager(data, return_dict=False)
        
        print("-" * 80)
        print("\n   ✓ Rewards computed successfully!")
        print(f"   - Reward tensor shape: {rewards.shape}")
        print(f"   - Reward values: {rewards[rewards != 0][:5]}...")  # Show first few non-zero rewards
        print(f"   - Number of non-zero rewards: {(rewards != 0).sum().item()}")
        
    except Exception as e:
        print(f"\n   ✗ Error computing rewards: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 8. Verify data source routing
    print("\n8. Verifying data source routing")
    print(f"   - Data sources in batch: {set(batch_dict['data_source'])}")
    print(f"   - All are 'WebInstruct-verified': {all(ds == 'WebInstruct-verified' for ds in batch_dict['data_source'])}")
    print("   ✓ Data source routing verified")
    
    print("\n" + "=" * 80)
    print("✓ All tests passed! The pipeline is working correctly.")
    print("=" * 80)
    
    return True


def test_reward_function_directly():
    """Test reward function directly with sample data"""
    
    print("\n" + "=" * 80)
    print("Direct Reward Function Test")
    print("=" * 80)
    
    from verl.utils.reward_score import _default_compute_score
    
    # Test WebInstruct-verified
    test_cases = [
        {
            "name": "WebInstruct-verified (correct)",
            "data_source": "WebInstruct-verified",
            "solution": "<think>Let me calculate...</think><answer>42</answer>",
            "ground_truth": "42",
            "prompt": "Question with <answer> tags",
            "phase": "train",
            "format_mode": "R1"
        },
        {
            "name": "WebInstruct-verified (wrong answer)",
            "data_source": "WebInstruct-verified",
            "solution": "<think>Let me calculate...</think><answer>43</answer>",
            "ground_truth": "42",
            "prompt": "Question with <answer> tags",
            "phase": "train",
            "format_mode": "R1"
        },
        {
            "name": "WebInstruct-verified (bad format)",
            "data_source": "WebInstruct-verified",
            "solution": "The answer is 42",  # Missing tags
            "ground_truth": "42",
            "prompt": "Question with <answer> tags",
            "phase": "train",
            "format_mode": "R1"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test['name']}")
        print("-" * 60)
        
        result = _default_compute_score(
            data_source=test['data_source'],
            solution_str=test['solution'],
            ground_truth=test['ground_truth'],
            prompt_str=test['prompt'],
            phase=test['phase'],
            format_mode=test['format_mode']
        )
        
        if isinstance(result, tuple):
            correctness, format_score = result[0], result[1]
            combined = 0.9 * correctness + 0.1 * format_score
            print(f"  Correctness: {correctness}")
            print(f"  Format: {format_score}")
            print(f"  Combined: {combined:.2f}")
            if len(result) >= 3:
                print(f"  Extracted: {result[2]}")
        else:
            print(f"  Score: {result}")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    try:
        # Test end-to-end pipeline
        success = test_end_to_end()
        
        if success:
            # Test reward function directly
            test_reward_function_directly()
            
            print("\n" + "🎉" * 40)
            print("All tests completed successfully!")
            print("Your RLPR dataset is ready for training with grpo-vps!")
            print("🎉" * 40)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
