# Fine-Tuning Vision Language Models (VLMs) with LoRA

This repository contains a Jupyter notebook demonstrating how to fine-tune Vision Language Models (VLMs) using **LoRA (Low-Rank Adaptation)**, **4-bit quantization**, and the **TRL (Transformer Reinforcement Learning)** library. The implementation uses the **Qwen2-VL-7B-Instruct** model and fine-tunes it on the **ChartQA** dataset for chart question-answering tasks.

## Table of Contents

- [Overview](#overview)
- [Key Technologies](#key-technologies)
- [Step-by-Step Code Explanation](#step-by-step-code-explanation)
- [Example Applications](#example-applications)
- [Sources and References](#sources-and-references)
- [Requirements](#requirements)
- [Usage](#usage)

## Overview

This notebook demonstrates a **parameter-efficient fine-tuning** approach for Vision Language Models. Instead of fine-tuning all model parameters (which would require massive computational resources), we use:

1. **LoRA (Low-Rank Adaptation)**: Adds small trainable adapter layers to the model, reducing trainable parameters from 8.3B to ~2.5M (0.03% of total parameters)
2. **4-bit Quantization**: Reduces memory footprint by quantizing model weights to 4-bit precision
3. **Gradient Checkpointing**: Trades computation time for memory efficiency

The notebook fine-tunes the model on the ChartQA dataset, which contains chart images with corresponding questions and answers, enabling the model to better understand and answer questions about visual data representations.

## Key Technologies

### Libraries Used

- **`transformers`**: Hugging Face library for loading and working with pre-trained models
- **`peft`**: Parameter-Efficient Fine-Tuning library for LoRA adapters
- **`trl`**: Transformer Reinforcement Learning library, providing `SFTTrainer` for supervised fine-tuning
- **`bitsandbytes`**: Enables 4-bit quantization for memory-efficient model loading
- **`datasets`**: Hugging Face library for loading and processing datasets

### Model

- **Qwen2-VL-7B-Instruct**: A 7-billion parameter vision-language model from Alibaba Cloud's Qwen team, capable of understanding both images and text

### Dataset

- **ChartQA**: A dataset containing chart images with questions and answers, used for training models to answer questions about visual data representations

## Step-by-Step Code Explanation

### Step 1: Environment Setup

```python
!pip3 install bitsandbytes peft trl
```

Installs the required libraries:
- `bitsandbytes`: For 4-bit quantization
- `peft`: For LoRA adapters
- `trl`: For the SFTTrainer

### Step 2: Import Dependencies

```python
import os
os.environ["WANDB_DISABLED"] = "true"  # Disable Weights & Biases logging

from datasets import load_dataset
import torch
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer
```

Key imports:
- `Qwen2VLForConditionalGeneration`: The VLM model architecture
- `Qwen2VLProcessor`: Handles image and text preprocessing
- `BitsAndBytesConfig`: Configuration for 4-bit quantization
- `LoraConfig`: Configuration for LoRA adapters
- `SFTTrainer`: Trainer for supervised fine-tuning

### Step 3: Configuration

```python
MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"
EPOCHS = 1
BATCH_SIZE = 1
GRADIENT_CHECKPOINTING = True
LEARNING_RATE = 2e-5
# ... other hyperparameters
```

Defines training hyperparameters:
- **BATCH_SIZE = 1**: Small batch size due to memory constraints with VLMs
- **GRADIENT_CHECKPOINTING = True**: Saves memory by recomputing activations during backpropagation
- **LEARNING_RATE = 2e-5**: Standard learning rate for fine-tuning
- **MAX_SEQ_LEN = 128**: Maximum sequence length for generation

### Step 4: Data Formatting Function

```python
def format_data(sample):
    return [
        {"role": "system", "content": [{"type": "text", "text": system_message}]},
        {"role": "user", "content": [
            {"type": "image", "image": sample["image"]},
            {"type": "text", "text": sample["query"]}
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": sample["label"][0]}]}
    ]
```

Converts raw dataset samples into the chat format expected by Qwen2-VL:
- **System message**: Defines the model's role and capabilities
- **User message**: Contains the image and question
- **Assistant message**: Contains the expected answer

### Step 5: Load and Format Dataset

```python
train_dataset, eval_dataset, test_dataset = load_dataset(
    "HuggingFaceM4/ChartQA", 
    split=["train[:1%]", "val[:1%]", "test[:1%]"]
)
train_dataset = [format_data(sample) for sample in train_dataset]
```

Loads ChartQA dataset (using 1% for demonstration) and formats each sample into the chat structure.

### Step 6: Load Model with Quantization

```python
if device == "cuda":
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, 
        device_map="auto", 
        quantization_config=bnb_config,
        use_cache=False  # Disable KV cache during training
    )
```

**4-bit Quantization Configuration**:
- `load_in_4bit=True`: Loads model weights in 4-bit precision
- `bnb_4bit_use_double_quant=True`: Applies quantization to quantization constants (further memory savings)
- `bnb_4bit_quant_type="nf4"`: Uses NormalFloat4 quantization (optimal for normally distributed weights)
- `bnb_4bit_compute_dtype=torch.bfloat16`: Uses bfloat16 for computations (maintains precision while saving memory)
- `use_cache=False`: Disables KV cache during training (saves memory, required for gradient checkpointing)

### Step 7: Configure LoRA Adapters

```python
peft_config = LoraConfig(
    lora_alpha=16,        # Scaling factor for LoRA weights
    lora_dropout=0.1,     # Dropout rate for LoRA layers
    r=8,                  # Rank of the low-rank matrices (lower = fewer parameters)
    bias="none",          # Don't train bias terms
    target_modules=["q_proj", "v_proj"],  # Apply LoRA to query and value projections
    task_type="CAUSAL_LM",
)
peft_model = get_peft_model(model, peft_config)
```

**LoRA Configuration Explained**:
- **`r=8`**: The rank of the low-rank decomposition. Lower values = fewer parameters but potentially less capacity
- **`lora_alpha=16`**: Scaling factor. The effective learning rate is `learning_rate * (lora_alpha / r)`
- **`target_modules=["q_proj", "v_proj"]`**: Applies LoRA adapters only to query and value projection layers in attention blocks
- **Result**: Reduces trainable parameters from 8.3B to 2.5M (0.03%)

### Step 8: Custom Data Collator

```python
def collate_fn(examples):
    texts = [processor.apply_chat_template(example, tokenize=False) for example in examples]
    image_inputs = [example[1]["content"][0]["image"] for example in examples]
    
    batch = processor(text=texts, images=image_inputs, return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100  # Ignore padding in loss
    batch["labels"] = batch["input_ids"]
    
    return batch
```

**Collator Function**:
- Applies chat template to convert structured messages into text format
- Extracts images from user messages
- Processes text and images together using the processor
- Sets labels for language modeling (masking padding tokens with -100)

### Step 9: Configure Training Arguments

```python
training_args = SFTConfig(
    output_dir="./output",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_checkpointing=GRADIENT_CHECKPOINTING,
    learning_rate=LEARNING_RATE,
    eval_strategy="steps",
    save_strategy="steps",
    dataset_kwargs={"skip_prepare_dataset": True},  # Required for VLMs
    remove_unused_columns=False,  # Required for VLMs
    optim="paged_adamw_32bit",  # Memory-efficient optimizer
)
```

**Key VLM-Specific Settings**:
- `dataset_kwargs={"skip_prepare_dataset": True}`: VLMs require custom data formatting
- `remove_unused_columns=False`: Preserves image columns needed for processing
- `optim="paged_adamw_32bit"`: Uses paged AdamW optimizer for memory efficiency

### Step 10: Initialize Trainer and Fine-Tune

```python
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=collate_fn,
    peft_config=peft_config,
    processing_class=processor.tokenizer,
)
trainer.train()
```

The `SFTTrainer` handles:
- Forward passes with images and text
- Loss computation
- Gradient updates (only for LoRA parameters)
- Evaluation and checkpointing

### Step 11: Save and Reload for Inference

```python
trainer.save_model(training_args.output_dir)  # Saves only LoRA adapters
# ... clear memory ...
model.load_adapter("./output")  # Load adapters for inference
```

Only the LoRA adapter weights are saved (~10MB), not the full model. For inference, reload the base model and attach the adapters.

## Example Applications

### 1. **Chart and Graph Analysis**
Fine-tune VLMs to answer questions about:
- Bar charts, line graphs, pie charts
- Financial data visualizations
- Scientific plots and diagrams
- Business intelligence dashboards

**Use Cases**:
- Automated report generation from charts
- Data extraction from visualizations
- Accessibility tools for visually impaired users

### 2. **Medical Image Analysis**
Fine-tune on medical imaging datasets to:
- Answer questions about X-rays, MRIs, CT scans
- Describe symptoms visible in images
- Assist in medical diagnosis workflows

**Use Cases**:
- Medical education and training
- Preliminary screening tools
- Clinical documentation assistance

### 3. **Document Understanding**
Fine-tune for document analysis tasks:
- Answer questions about forms, invoices, receipts
- Extract information from structured documents
- Understand diagrams and technical drawings

**Use Cases**:
- Automated document processing
- Invoice and receipt parsing
- Technical documentation analysis

### 4. **Retail and E-commerce**
Fine-tune for product understanding:
- Answer questions about product images
- Describe product features and attributes
- Compare products visually

**Use Cases**:
- Product recommendation systems
- Automated product descriptions
- Visual search and filtering

### 5. **Educational Content**
Fine-tune for educational applications:
- Answer questions about diagrams in textbooks
- Explain scientific concepts from images
- Provide step-by-step visual instructions

**Use Cases**:
- Interactive learning platforms
- Homework assistance tools
- Educational content generation

### 6. **Autonomous Systems**
Fine-tune for robotics and autonomous vehicles:
- Understand scene context from camera feeds
- Answer questions about environment state
- Make decisions based on visual input

**Use Cases**:
- Robot navigation and manipulation
- Autonomous vehicle perception
- Surveillance and monitoring systems

### 7. **Content Moderation**
Fine-tune for content analysis:
- Detect inappropriate content in images
- Answer questions about image content
- Classify and tag visual content

**Use Cases**:
- Social media moderation
- Content filtering systems
- Automated tagging and categorization

## Sources and References

### Primary Source
- **YouTube Tutorial**: [Fine-Tune Visual Language Models (VLMs) - HuggingFace, PyTorch, LoRA, Quantization, TRL](https://www.youtube.com/watch?v=3ypHZayanBI)
  - Channel: @uygar_kurt
  - This notebook is inspired by and based on this tutorial

### Research Papers

1. **LoRA (Low-Rank Adaptation)**
   - Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." *arXiv preprint arXiv:2106.09685*.
   - [Paper Link](https://arxiv.org/abs/2106.09685)

2. **QLoRA (Quantized LoRA)**
   - Dettmers, T., et al. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs." *arXiv preprint arXiv:2305.14314*.
   - [Paper Link](https://arxiv.org/abs/2305.14314)

3. **Qwen2-VL Model**
   - Qwen Team. (2024). "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution." *arXiv preprint arXiv:2409.12191*.
   - [Paper Link](https://arxiv.org/abs/2409.12191)
   - [Model Card](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)

4. **ChartQA Dataset**
   - Masry, A., et al. (2022). "ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning." *Findings of the Association for Computational Linguistics: EMNLP 2022*.
   - [Paper Link](https://aclanthology.org/2022.findings-emnlp.50/)
   - [Dataset](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)

### Libraries and Documentation

1. **Hugging Face Transformers**
   - [Documentation](https://huggingface.co/docs/transformers)
   - [Qwen2-VL Documentation](https://huggingface.co/docs/transformers/model_doc/qwen2_vl)

2. **PEFT (Parameter-Efficient Fine-Tuning)**
   - [Documentation](https://huggingface.co/docs/peft)
   - [LoRA Guide](https://huggingface.co/docs/peft/conceptual_guides/lora)

3. **TRL (Transformer Reinforcement Learning)**
   - [Documentation](https://huggingface.co/docs/trl)
   - [SFTTrainer Documentation](https://huggingface.co/docs/trl/sft_trainer)

4. **BitsAndBytes**
   - [Documentation](https://github.com/TimDettmers/bitsandbytes)
   - [Quantization Guide](https://huggingface.co/docs/transformers/main/en/quantization)

5. **Hugging Face VLM Fine-Tuning Cookbook**
   - [Fine-Tuning VLMs with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl)

## Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA support (recommended: 16GB+ VRAM)
- **RAM**: 16GB+ system RAM recommended
- **Storage**: ~20GB free space for model and dataset

### Software
- Python 3.8+
- CUDA 11.8+ (for GPU support)
- PyTorch 2.0+

### Python Packages
```
bitsandbytes>=0.48.0
peft>=0.16.0
trl>=0.25.0
transformers>=4.53.0
datasets>=3.0.0
torch>=2.3.0
accelerate>=0.21.0
```

## Usage

1. **Install Dependencies**:
   ```bash
   pip install bitsandbytes peft trl transformers datasets torch accelerate
   ```

2. **Open the Notebook**:
   ```bash
   jupyter notebook finetuning-vlms.ipynb
   ```

3. **Run Cells Sequentially**:
   - The notebook is designed to be run cell-by-cell from top to bottom
   - Ensure you have GPU access for optimal performance
   - Adjust `BATCH_SIZE` and dataset splits based on your hardware constraints

4. **Customize for Your Use Case**:
   - Replace the ChartQA dataset with your own dataset
   - Modify the `format_data` function to match your data structure
   - Adjust hyperparameters based on your specific task

## Notes

- **Memory Efficiency**: The combination of 4-bit quantization and LoRA allows fine-tuning large VLMs on consumer GPUs
- **Dataset Size**: The notebook uses 1% of the ChartQA dataset for demonstration. For better results, use more data
- **Inference**: After fine-tuning, only the LoRA adapters (~10MB) need to be saved and loaded, making deployment efficient
- **Performance**: Fine-tuning on a small subset may not show significant improvements. Use larger datasets for production applications

## License

This notebook is provided for educational purposes. Please refer to the licenses of the underlying models and datasets:
- Qwen2-VL: [License](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
- ChartQA: Check dataset card for license information

