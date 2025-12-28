# # Copyright 2024 Bytedance Ltd. and/or its affiliates
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #     http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.
# # from . import gsm8k, math, prime_math, prime_code

import re
import os
import httpx
import openai
# Initialize API client for model-based judge (optional)
try:
    from . import prime_math
    from . import prime_math_train
    from . import multi_choice
except:
    import prime_math
    import prime_math_train
    import multi_choice

# used_model = os.environ.get('USED_MODEL', None)  # 'gpt', 'gpt-4o', 'gpt-4.1', 'no_api'
# if used_model in ['gpt-4o', 'gpt-4.1']:
#     client = OpenAIClient(
#         api_key=os.environ.get('OPENAI_API_KEY', None),
#         api_base=os.environ.get('OPENAI_API_BASE', None),
#         model=used_model,
#         max_tokens=12288,
#     )
# elif used_model == 'no_api':
#     print("We do not use API for evaluation")
# else:
#     client_ip = os.environ.get('CLIENT_IP', 'http://127.0.0.1:8001')
#     print(f"Using chat client at {client_ip}")
#     client = ChatClient(server_url=client_ip, model="qwen")

used_model ='gpt-4.1'
api_key = "sk-EJ5TJqSmFNleaOZZj6ToTKmacO2rxPEyE8Y1RZXM24vJaAuy"
base_url = "https://yibuapi.com/v1"
httpx_client = httpx.Client(verify=False)
client = openai.OpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=httpx_client
    )



# Prompt for multiple-choice option extraction
prompt = '''**Task:**  
Given a **question** and a **model_response** to a multiple-choice problem, extract the exact option (e.g., A, B, C, D) that the model selects as its answer. If the response does not explicitly state an option but implies an answer, infer the most likely choice. If no clear option is provided, return "Unclear."

### Example 1:  
- **Question**: ```What is the capital of France? (A) London (B) Paris (C) Berlin (D) Rome```  
- **Model Response**: ```The correct answer is Paris, which corresponds to option B.```  
- **Extracted Option**: \\boxed{{B}}

### Example 2:  
- **Question**: ```Which element has the chemical symbol 'O'? (A) Gold (B) Oxygen (C) Carbon (D) Iron```  
- **Model Response**: ```Oxygen is the element with symbol 'O'.```  
- **Extracted Option**: \\boxed{{B}} 

### Your Task:  
- **Question**: ```{question}```
- **Model Response**: ```{model_response}```
NOTE: Please do not try to solve the problem or provide an answer! Instead, focus on extracting the option!
Please think step-by-step and put your final extracted option, i.e., A, B, C, etc in \\boxed{{}}.'''


# Prompt for math answer comparison
math_prompt = '''**Task:**  
Given a **question** and a **model_response** to a math problem, extract the concise answer from the **model_response**.

Example 1. **Math (Symbolic):**  
- Model Answer: ```x = 2```  
- Ground Truth: ```2```  
- Output: \\boxed{{Y}}  

Example 2. **Math (Unit Conversion):**  
- Problem: ```Convert 300 seconds to minutes.```  
- Model Answer: ```5 minutes.```  
- Ground Truth: ```5```  
- Output: \\boxed{{Y}}

Example 3. **Math:**  
- Model Answer: ```x = \\frac{{1}}{{3}}```  
- Ground Truth: ```x = \\frac{{2}}{{3}}```  
- Output: \\boxed{{N}}

### Your Task:  
- **Question**: ```{question}```
- **Model Response**: ```{model_response}```
- **Ground Truth**: ```{ground_truth}```

NOTE: Please do NOT try to solve the problem or provide an answer by yourself! Instead, focus on EXTRACT the origin answer from the **model_response** and then decide whether this answer is aligned with the ground truth (yes for aligned, no for not-aligned).
Please put your final extracted option, i.e., "Y" or "N" in \\boxed{{}}.'''


def format_reward(predict_str: str, prompt_str: str, format_mode='R1') -> float:
    """Check if the response follows the required format."""
    def _validate_tags(input_string):
        if format_mode == 'R1':
            tags = ['<think>', '</think>', '<answer>', '</answer>']
        elif format_mode == 'R1_nothink':
            tags = ['<answer>', '</answer>']
        for tag in tags:
            if tag not in input_string:
                return 0.0
        return 1.0

    if '<answer>' in prompt_str and '</answer>' in prompt_str:
        if _validate_tags(predict_str) == 0.0:
            return 0.0
        if format_mode == 'R1':
            pattern = re.compile(r'<think>.*</think>.*<answer>.*</answer>.*', re.DOTALL)
        elif format_mode == 'R1_nothink':
            pattern = re.compile(r'.*<answer>.*</answer>.*', re.DOTALL)
        match_result = re.fullmatch(pattern, predict_str)
    elif '\\boxed{' in prompt_str:
        pattern = re.compile(r'.*\\boxed\{.*\}.*', re.DOTALL)
        match_result = re.fullmatch(pattern, predict_str)
    else:
        return 1.0
    
    return 1.0 if match_result else 0.0


def get_raw_question_from_prompt(prompt_str):
    """Extract the raw question from prompt."""
    if 'user\n' in prompt_str:
        question = prompt_str.split('user\n')[-1]
    elif 'User: ' in prompt_str:
        question = prompt_str.split('User: ')[-1]
    else:
        question = prompt_str
    
    if 'Question:\n' in question:
        question = question.split('Question:\n')[-1]
    
    question = question.replace('Format your response as follows: "The correct answer is (insert answer here)"', '')
    question = question.replace(r'Please reason step by step, and put your final answer within \boxed{}.', '')
    question = question.strip()
    
    if 'What is the correct answer to this question: ' in question:
        question = question.replace('What is the correct answer to this question: ', '')
    if question.endswith('\nassistant\n'):
        question = question[:-len('\nassistant\n')]
    while '<|im_end|>' in question:
        question = question.replace('<|im_end|>', '')
    while '<|im_start|>' in question:
        question = question.replace('<|im_start|>', '')
    return question.strip()


def extract_option(judge_response):
    """Extract option from judge response."""
    pattern = r'\\boxed\{([a-z])\}'
    match = re.findall(pattern, judge_response)
    if match:
        return match[-1]
    return None


def _default_compute_score(data_source, solution_str, ground_truth, extra_info=None, prompt_str=None, phase='train', format_mode='R1'):
    """
    Compute score for different data sources with format checking.
    
    Args:
        data_source: Name of the dataset
        solution_str: Model's generated solution
        ground_truth: Ground truth answer
        extra_info: Extra information (optional)
        prompt_str: The prompt used (for format checking)
        phase: 'train' or 'validation'
        format_mode: 'R1' (with <think>) or 'R1_nothink' (without <think>)
    
    Returns:
        Tuple of (correctness_score, format_score, extracted_answer, judge_source, judge_response)
        For backward compatibility, can also return just float or dict
    """
    # Calculate format score
    # breakpoint()
    format_score = format_reward(solution_str, prompt_str, format_mode=format_mode) if prompt_str else 1.0
    
    # Handle GSM8K
    if data_source == "openai/gsm8k":
        from . import gsm8k
        res = gsm8k.compute_score(solution_str, ground_truth)
    
    # Handle MATH datasets with math_verify
    elif data_source.startswith('NuminaMath') or data_source.startswith('AIME') or data_source.startswith('AMC') or data_source.startswith('MATH500') or data_source.startswith('math_dapo') or data_source.startswith('DeepScaleR'):
        from . import math_verify
        res = math_verify.compute_score(solution_str, ground_truth)
    
    elif data_source in ["TianHongZXY/AIME2024", "TianHongZXY/amc23", "TianHongZXY/AIME2025", "TianHongZXY/aime-1983-2025", "TianHongZXY/MATH","EVAL"]:
        from . import math_verify
        res = math_verify.compute_score(solution_str, ground_truth)
    
    # Handle multiple choice datasets (WebInstruct-verified-val, gpqa_diamond, MMLUPro, etc.)
    elif 'gpqa_diamond' in data_source or 'HellaSwag' in data_source or 'WebInstruct-verified-val' in data_source or 'MMLUPro' in data_source or 'SuperGPQA' in data_source:
        # print("=====multi-choice!!====")
        if 'MMLUPro' in data_source or 'SuperGPQA' in data_source:
            options = 'ABCDEFGHIJKLMNOP'
        elif 'gpqa_diamond' in data_source or 'HellaSwag' in data_source or 'WebInstruct-verified-val' in data_source:
            options = 'ABCD'
        else:
            raise ValueError(f"Unknown options for data_source: {data_source}")
        
        res = multi_choice.compute_score(solution_str, ground_truth, options=options, prompt_str=prompt_str)
    
    # Handle WebInstruct-verified and other math training datasets
    elif any(dataset_name in data_source for dataset_name in [
        "WebInstruct-verified", 
        'OlympiadBench', "Minerva", "TheoremQA"
    ]):
        if phase == 'train':
            # print("========== phase == 'train' ==========")
            # breakpoint()
            res = prime_math_train.compute_score(solution_str, ground_truth)
        elif phase == 'validation':
            from . import prime_math
            res = prime_math.compute_score(solution_str, ground_truth)
        else:
            raise NotImplementedError(f"phase {phase} not in the implementation")

    else:
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")

    # Model-based judge for validation (optional second-pass evaluation)
    from_judge = 'rule'
    judge_response = '' ## 如果答案提取异常，启动gpt
    
    if used_model in ['gpt-4o', 'gpt-4.1']:
        flag = True
    elif used_model == 'no_api':
        flag = False
    else:
        flag = (res[0] != 1 and res[0] != True)
    
    # # Apply model-based judge only during validation and when rule-based fails
    # if phase == 'validation' and flag and prompt_str:
    #     question = get_raw_question_from_prompt(prompt_str)
    #     model_response = solution_str
        
    #     if 'user\n' in model_response:
    #         model_response = model_response.split('user\n')[0]
        
    #     # Select appropriate prompt template
    #     if any(dataset_name in data_source for dataset_name in [
    #         "Math-500", "AMC2023", "OlympiadBench", "Minerva", "TheoremQA", "AIME2024"
    #     ]):
    #         selected_prompt = math_prompt
    #     elif 'gpqa_diamond' in data_source or 'WebInstruct-verified-val' in data_source or 'MMLUPro' in data_source or 'SuperGPQA' in data_source:
    #         selected_prompt = prompt
    #     else:
    #         selected_prompt = None
        
    #     if selected_prompt:
    #         sent_prompt = selected_prompt.format(
    #             question=question, 
    #             ground_truth=ground_truth, 
    #             model_response=model_response
    #         )
            
    #         try:

    #             response = client.chat.completions.create(
    #                 model="gpt-5",
    #                 messages=
    #                 [
    #                     {"role": "system", "content": "You are a helpful assistant."},
    #                     {"role": "user", "content": sent_prompt}
    #                 ],
    #                 temperature=0.7,
    #             )
                
    #             judge_response = response["choices"][0].message.content.strip()
        
    #             if judge_response:
    #                 extracted_option = extract_option(judge_response.lower())
    #                 if extracted_option:
    #                     extracted_option = extracted_option.strip().upper()
                    
    #                 correct = extracted_option and (
    #                     (selected_prompt == prompt and extracted_option.lower() == str(ground_truth).lower()) or 
    #                     (selected_prompt == math_prompt and extracted_option == 'Y')
    #                 )
                    
    #                 if correct:
    #                     res = (1.0 if isinstance(res[0], (int, float)) else True, res[1] if isinstance(res, tuple) else '')
    #                     from_judge = 'model'
    #         except Exception as e:
    #             print(f"Model-based judge failed: {e}")

    # Return format compatible with both old and new usage
    if isinstance(res, dict):
        return res
    elif isinstance(res, (int, float, bool)):
        return float(res)
    elif isinstance(res, tuple):
        # Extended return format: (correctness, format_score, extracted_answer, judge_source, judge_response)
        if len(res) >= 2:
            return float(res[0]), format_score, res[1], from_judge, judge_response
        else:
            return float(res[0])
    else:
        return float(res[0])
