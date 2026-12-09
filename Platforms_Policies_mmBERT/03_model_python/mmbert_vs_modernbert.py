"""
mmBERT Classification (with hyperparametr optimisation)
Dataset: 800 French sentences from 'merged_data_1.xlsx'
Task: Binary classification ('uninformative' 0 / 'informative' 1)
Author: Alice Zanni
Date: 2025
Enhanced with: Hyperparameter optimization, Cross-validation, Model comparison, Robustness, Error Analysis
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModel,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from transformers.modeling_outputs import SequenceClassifierOutput
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from scipy import stats
import warnings
import json
import os
from collections import defaultdict
import re
from typing import Dict, List, Tuple, Optional
import itertools
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# HYPERPARAMETER CONFIGURATION
# ============================================================================
@dataclass
class HyperparameterConfig:
    """Configuration for hyperparameter search"""
    learning_rate: float
    batch_size: int
    num_epochs: int
    weight_decay: float
    warmup_ratio: float = 0.1

    def __str__(self):
        return f"lr={self.learning_rate}_bs={self.batch_size}_ep={self.num_epochs}_wd={self.weight_decay}"

    def to_dict(self):
        return asdict(self)


# Define hyperparameter search space
HYPERPARAMETER_GRID = {
    'learning_rate': [1e-5, 3e-5, 5e-5],
    'batch_size': [8, 16, 32],
    'num_epochs': [3, 5, 7],
    'weight_decay': [0.001, 0.01, 0.1],
}

# For quick testing, use smaller grid
HYPERPARAMETER_GRID_SMALL = {
    'learning_rate': [2e-5, 3e-5],
    'batch_size': [16, 32],
    'num_epochs': [3, 5],
    'weight_decay': [0.01, 0.05],
}

# one epoch might be enough ?
# derniere layer ?

# ============================================================================
# UTILITY: SET RANDOM SEEDS
# ============================================================================
def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================================
# MODEL DEFINITION: mmBERT
# ============================================================================
class MmBertClassifier(nn.Module):
    """mmBERT encoder + classifier for binary classification."""
    def __init__(
        self,
        base_model_name: str = "jhu-clsp/mmBERT-base",
        num_labels: int = 2,
        num_sources: int = 1,
        source_emb_dim: int = 8
    ):
        super().__init__()
        self.base_model_name = base_model_name
        self.num_labels = num_labels
        self.num_sources = num_sources
        self.source_emb_dim = source_emb_dim

        self.mmbert = AutoModel.from_pretrained(base_model_name)
        self.config = self.mmbert.config
        hidden_size = self.config.hidden_size

        self.source_emb = nn.Embedding(num_sources, source_emb_dim)

        dropout_prob = getattr(self.config, 'classifier_dropout', None) \
                       or getattr(self.config, 'hidden_dropout', None) \
                       or getattr(self.config, 'hidden_dropout_prob', 0.1)
        self.dropout = nn.Dropout(dropout_prob)

        self.classifier = nn.Linear(hidden_size + source_emb_dim, num_labels)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        source_id=None,
        labels=None,
        **kwargs,
    ):
        valid_keys = [
            "input_ids", "attention_mask", "token_type_ids", "position_ids",
            "head_mask", "inputs_embeds", "output_attentions",
            "output_hidden_states", "return_dict"
        ]
        mmbert_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
        outputs = self.mmbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **mmbert_kwargs,
        )

        cls_repr = outputs.last_hidden_state[:, 0]

        if source_id is None:
            raise ValueError("Batch must include `source_id`")
        src_emb = self.source_emb(source_id)

        combined = torch.cat([cls_repr, src_emb], dim=-1)
        combined = self.dropout(combined)

        logits = self.classifier(combined)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states if hasattr(outputs, "hidden_states") else None,
            attentions=outputs.attentions if hasattr(outputs, "attentions") else None,
        )

    def save_pretrained(self, save_directory):
        """Save model weights and config"""
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        config = {
            "base_model_name": self.base_model_name,
            "num_labels": self.num_labels,
            "num_sources": self.num_sources,
            "source_emb_dim": self.source_emb_dim,
        }
        with open(os.path.join(save_directory, "model_config.json"), "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_pretrained(cls, load_directory):
        """Load model from saved weights and config"""
        config_path = os.path.join(load_directory, "model_config.json")
        with open(config_path, "r") as f:
            config = json.load(f)
        model = cls(
            base_model_name=config["base_model_name"],
            num_labels=config["num_labels"],
            num_sources=config["num_sources"],
            source_emb_dim=config["source_emb_dim"],
        )
        weights_path = os.path.join(load_directory, "pytorch_model.bin")
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model


# ============================================================================
# MODEL DEFINITION: ModernBERT
# ============================================================================
class ModernBertClassifier(nn.Module):
    """ModernBERT encoder + classifier for binary classification."""
    def __init__(
        self,
        base_model_name: str = "answerdotai/ModernBERT-base",
        num_labels: int = 2,
        num_sources: int = 1,
        source_emb_dim: int = 8
    ):
        super().__init__()
        self.base_model_name = base_model_name
        self.num_labels = num_labels
        self.num_sources = num_sources
        self.source_emb_dim = source_emb_dim

        self.bert = AutoModel.from_pretrained(base_model_name)
        self.config = self.bert.config
        hidden_size = self.config.hidden_size

        self.source_emb = nn.Embedding(num_sources, source_emb_dim)

        dropout_prob = getattr(self.config, 'classifier_dropout', None) \
                       or getattr(self.config, 'hidden_dropout', None) \
                       or getattr(self.config, 'hidden_dropout_prob', 0.1)
        self.dropout = nn.Dropout(dropout_prob)

        self.classifier = nn.Linear(hidden_size + source_emb_dim, num_labels)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        source_id=None,
        labels=None,
        **kwargs,
    ):
        valid_keys = [
            "input_ids", "attention_mask", "token_type_ids", "position_ids",
            "head_mask", "inputs_embeds", "output_attentions",
            "output_hidden_states", "return_dict"
        ]
        bert_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **bert_kwargs,
        )

        cls_repr = outputs.last_hidden_state[:, 0]

        if source_id is None:
            raise ValueError("Batch must include `source_id`")
        src_emb = self.source_emb(source_id)

        combined = torch.cat([cls_repr, src_emb], dim=-1)
        combined = self.dropout(combined)

        logits = self.classifier(combined)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states if hasattr(outputs, "hidden_states") else None,
            attentions=outputs.attentions if hasattr(outputs, "attentions") else None,
        )

    def save_pretrained(self, save_directory):
        """Save model weights and config"""
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        config = {
            "base_model_name": self.base_model_name,
            "num_labels": self.num_labels,
            "num_sources": self.num_sources,
            "source_emb_dim": self.source_emb_dim,
        }
        with open(os.path.join(save_directory, "model_config.json"), "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_pretrained(cls, load_directory):
        """Load model from saved weights and config"""
        config_path = os.path.join(load_directory, "model_config.json")
        with open(config_path, "r") as f:
            config = json.load(f)
        model = cls(
            base_model_name=config["base_model_name"],
            num_labels=config["num_labels"],
            num_sources=config["num_sources"],
            source_emb_dim=config["source_emb_dim"],
        )
        weights_path = os.path.join(load_directory, "pytorch_model.bin")
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model


# ============================================================================
# DATA LOADING
# ============================================================================
def load_pdfe_data(
    excel_path: str,
    text_column: str = "sentence",
    label_column: str = "uninformative",
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load PDFE Excel file and prepare train/test split."""
    print("\n" + "="*80)
    print("📂 LOADING DATASET")
    print("="*80)

    try:
        df = pd.read_excel(excel_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ Excel file not found: {excel_path}")
    except Exception as e:
        raise RuntimeError(f"❌ Error reading Excel file: {e}")

    # Clean and validate data
    df = df[df[label_column].isin([0, 1])]
    df = df.dropna(subset=[text_column, label_column])
    df[label_column] = df[label_column].astype(int)

    if not set(df[label_column].unique()).issubset({0, 1}):
        raise ValueError("❌ Labels must be 0 or 1.")

    # Stratified split
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df[label_column], random_state=random_state
    )

    print(f"Total examples: {len(df)}")
    print(f"Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Test: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    print(f"\nClass distribution:")
    print(f"  Uninformative (0): {(df[label_column]==0).sum()} "
          f"({(df[label_column]==0).sum()/len(df)*100:.1f}%)")
    print(f"  Informative (1): {(df[label_column]==1).sum()} "
          f"({(df[label_column]==1).sum()/len(df)*100:.1f}%)")

    return train_df, test_df, df


# ============================================================================
# DATASET PREPARATION
# ============================================================================
def prepare_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer,
    text_column: str = "sentence",
    label_column: str = "uninformative",
    max_length: int = 256,
    num_sources: int = 1
) -> DatasetDict:
    """Convert DataFrames to HuggingFace Datasets and tokenize."""
    train_data = {
        'text': train_df[text_column].tolist(),
        'labels': train_df[label_column].tolist(),
        'source_id': [0] * len(train_df)
    }
    test_data = {
        'text': test_df[text_column].tolist(),
        'labels': test_df[label_column].tolist(),
        'source_id': [0] * len(test_df)
    }

    raw_datasets = DatasetDict(
        train=Dataset.from_dict(train_data),
        test=Dataset.from_dict(test_data),
    )

    def preprocess_function(examples):
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        tokenized["labels"] = examples["labels"]
        tokenized["source_id"] = examples["source_id"]
        return tokenized

    tokenized_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
        desc="Tokenizing",
    )
    return tokenized_datasets


# ============================================================================
# METRICS
# ============================================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


# ============================================================================
# HYPERPARAMETER OPTIMIZATION
# ============================================================================
def optimize_hyperparameters(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_type: str = "mmbert",
    model_name: Optional[str] = None,
    search_grid: Optional[Dict] = None,
    use_small_grid: bool = True,
    max_trials: Optional[int] = None,
    random_seed: int = 42
) -> Tuple[HyperparameterConfig, Dict]:
    """
    Perform hyperparameter optimization using grid search.

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        model_type: "mmbert" or "modernbert"
        model_name: Override default model name
        search_grid: Custom search grid (if None, uses default)
        use_small_grid: If True, uses HYPERPARAMETER_GRID_SMALL
        max_trials: Maximum number of combinations to try (None = all)
        random_seed: Random seed for reproducibility

    Returns:
        best_config, all_results
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_name is None:
        if model_type == "mmbert":
            model_name = "jhu-clsp/mmBERT-base"
        elif model_type == "modernbert":
            model_name = "answerdotai/ModernBERT-base"
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    print("\n" + "="*80)
    print(f"🔍 HYPERPARAMETER OPTIMIZATION - {model_type.upper()}")
    print("="*80)
    print(f"Model: {model_name}")
    print(f"Device: {device}")

    # Select search grid
    if search_grid is None:
        search_grid = HYPERPARAMETER_GRID_SMALL if use_small_grid else HYPERPARAMETER_GRID

    # Generate all combinations
    keys = list(search_grid.keys())
    values = list(search_grid.values())
    all_combinations = list(itertools.product(*values))

    if max_trials is not None and max_trials < len(all_combinations):
        print(f"Randomly sampling {max_trials} out of {len(all_combinations)} combinations")
        np.random.seed(random_seed)
        indices = np.random.choice(len(all_combinations), max_trials, replace=False)
        all_combinations = [all_combinations[i] for i in indices]

    print(f"Total combinations to try: {len(all_combinations)}")
    print(f"Search space: {search_grid}")

    # Track results
    results = []
    best_f1 = 0
    best_config = None

    # Tokenizer (shared)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    for idx, combination in enumerate(all_combinations):
        config_dict = dict(zip(keys, combination))
        config = HyperparameterConfig(**config_dict)

        print(f"\n{'─'*80}")
        print(f"Trial {idx+1}/{len(all_combinations)}: {config}")
        print(f"{'─'*80}")

        try:
            # Prepare datasets
            tokenized_datasets = prepare_datasets(
                train_df, val_df, tokenizer, max_length=256, num_sources=1
            )

            # Create model
            if model_type == "mmbert":
                model = MmBertClassifier(
                    base_model_name=model_name,
                    num_labels=2,
                    num_sources=1,
                    source_emb_dim=8
                )
            elif model_type == "modernbert":
                model = ModernBertClassifier(
                    base_model_name=model_name,
                    num_labels=2,
                    num_sources=1,
                    source_emb_dim=8
                )
            else:
                raise ValueError(f"Unknown model_type: {model_type}")

            model.to(device)

            # Training arguments
            output_dir = f"./hyperparam_search_{model_type}/trial_{idx}"
            training_args = TrainingArguments(
                output_dir=output_dir,
                eval_strategy="epoch",
                save_strategy="epoch",
                learning_rate=config.learning_rate,
                per_device_train_batch_size=config.batch_size,
                per_device_eval_batch_size=config.batch_size * 2,
                num_train_epochs=config.num_epochs,
                weight_decay=config.weight_decay,
                warmup_ratio=config.warmup_ratio,
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                greater_is_better=True,
                logging_steps=50,
                fp16=torch.cuda.is_available(),
                report_to="none",
                seed=random_seed,
                save_total_limit=1,  # Save space
            )

            # Data collator
            data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

            # Trainer
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_datasets["train"],
                eval_dataset=tokenized_datasets["test"],
                tokenizer=tokenizer,
                compute_metrics=compute_metrics,
                data_collator=data_collator,
            )

            # Train
            trainer.train()

            # Evaluate
            metrics = trainer.evaluate()

            # Store results
            result = {
                'config': config.to_dict(),
                'config_str': str(config),
                'accuracy': metrics['eval_accuracy'],
                'precision': metrics['eval_precision'],
                'recall': metrics['eval_recall'],
                'f1': metrics['eval_f1'],
                'loss': metrics['eval_loss']
            }
            results.append(result)

            print(f"✅ F1: {metrics['eval_f1']:.4f} | Acc: {metrics['eval_accuracy']:.4f} | "
                  f"P: {metrics['eval_precision']:.4f} | R: {metrics['eval_recall']:.4f}")

            # Update best
            if metrics['eval_f1'] > best_f1:
                best_f1 = metrics['eval_f1']
                best_config = config
                print(f"🌟 New best F1: {best_f1:.4f}")

            # Clear memory
            del model
            del trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"❌ Trial failed: {e}")
            results.append({
                'config': config.to_dict(),
                'config_str': str(config),
                'error': str(e)
            })

    # Summary
    print("\n" + "="*80)
    print("📊 HYPERPARAMETER SEARCH RESULTS")
    print("="*80)

    # Sort by F1
    valid_results = [r for r in results if 'f1' in r]
    valid_results.sort(key=lambda x: x['f1'], reverse=True)

    print(f"\nTop 5 configurations:")
    print(f"{'Rank':<6} {'F1':<8} {'Acc':<8} {'Prec':<8} {'Rec':<8} Configuration")
    print("─"*80)
    for i, result in enumerate(valid_results[:5], 1):
        print(f"{i:<6} {result['f1']:<8.4f} {result['accuracy']:<8.4f} "
              f"{result['precision']:<8.4f} {result['recall']:<8.4f} {result['config_str']}")

    print(f"\n🏆 Best configuration:")
    print(f"   {best_config}")
    print(f"   F1-Score: {best_f1:.4f}")

    return best_config, {'all_results': results, 'best_config': best_config.to_dict(), 'best_f1': best_f1}


# ============================================================================
# MODEL TRAINING WITH HYPERPARAMETERS
# ============================================================================
def train_classifier_with_config(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: HyperparameterConfig,
    model_type: str = "mmbert",
    model_name: Optional[str] = None,
    output_dir: str = "./classifier",
    max_length: int = 256,
    source_emb_dim: int = 8,
    num_sources: int = 1
) -> Tuple:
    """
    Train classifier with specific hyperparameter configuration.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_name is None:
        if model_type == "mmbert":
            model_name = "jhu-clsp/mmBERT-base"
        elif model_type == "modernbert":
            model_name = "answerdotai/ModernBERT-base"
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    print(f"\n{'='*80}")
    print(f"🚀 TRAINING {model_type.upper()} WITH OPTIMIZED HYPERPARAMETERS")
    print(f"{'='*80}")
    print(f"Model: {model_name}")
    print(f"Config: {config}")
    print(f"Device: {device}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Prepare datasets
    tokenized_datasets = prepare_datasets(
        train_df, test_df, tokenizer, max_length=max_length, num_sources=num_sources
    )

    # Create model
    if model_type == "mmbert":
        model = MmBertClassifier(
            base_model_name=model_name,
            num_labels=2,
            num_sources=num_sources,
            source_emb_dim=source_emb_dim
        )
    elif model_type == "modernbert":
        model = ModernBertClassifier(
            base_model_name=model_name,
            num_labels=2,
            num_sources=num_sources,
            source_emb_dim=source_emb_dim
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.to(device)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        num_train_epochs=config.num_epochs,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=10,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42,
    )

    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )

    # Train
    trainer.train()

    # Evaluate
    metrics = trainer.evaluate()
    print("\n" + "="*80)
    print(f"📊 {model_type.upper()} EVALUATION RESULTS")
    print("="*80)
    print(f"Accuracy: {metrics['eval_accuracy']:.4f}")
    print(f"Precision: {metrics['eval_precision']:.4f}")
    print(f"Recall: {metrics['eval_recall']:.4f}")
    print(f"F1 Score: {metrics['eval_f1']:.4f}")

    # Get predictions
    predictions = trainer.predict(tokenized_datasets["test"])
    pred_labels = np.argmax(predictions.predictions, axis=-1)
    true_labels = predictions.label_ids

    # Save model
    model.save_pretrained(f"{output_dir}/final_model")
    tokenizer.save_pretrained(f"{output_dir}/final_model")

    # Save config
    with open(f"{output_dir}/hyperparameters.json", 'w') as f:
        json.dump(config.to_dict(), f, indent=2)

    print(f"\n✅ Model saved to {output_dir}/final_model")

    return trainer, metrics, pred_labels, true_labels


# ============================================================================
# MAIN EXECUTION WITH HYPERPARAMETER OPTIMIZATION
# ============================================================================
def main_with_optimization(
    excel_path: str = "/content/drive/MyDrive/RA/merged_data_1.xlsx",
    use_small_grid: bool = True,
    max_trials_per_model: Optional[int] = None,
    run_robustness_tests: bool = True
):
    """
    Main pipeline with hyperparameter optimization.

    IMPORTANT: Only ModernBERT hyperparameters are optimized.
    mmBERT uses default hyperparameters from original comparison.

    Args:
        excel_path: Path to data
        use_small_grid: Use small search grid (faster)
        max_trials_per_model: Maximum trials per model (None = all)
        run_robustness_tests: Whether to run robustness tests
    """
    set_seed(42)

    print("\n" + "="*80)
    print(" "*5 + "🚀 mmBERT (DEFAULT) vs ModernBERT (OPTIMIZED) COMPARISON 🚀")
    print("="*80)

    # Load data
    train_df, test_df, full_df = load_pdfe_data(excel_path, test_size=0.2)

    # Further split train into train/val for hyperparameter search (only for ModernBERT)
    train_subset, val_subset = train_test_split(
        train_df, test_size=0.2, stratify=train_df['uninformative'], random_state=42
    )

    print(f"\n📊 Data splits:")
    print(f"  Train (full set for mmBERT): {len(train_df)} ({len(train_df)/len(full_df)*100:.1f}%)")
    print(f"  Train (for ModernBERT hyperparam search): {len(train_subset)} ({len(train_subset)/len(full_df)*100:.1f}%)")
    print(f"  Validation (for ModernBERT hyperparam search): {len(val_subset)} ({len(val_subset)/len(full_df)*100:.1f}%)")
    print(f"  Test (final evaluation): {len(test_df)} ({len(test_df)/len(full_df)*100:.1f}%)")

    results = {}

    # ========================================================================
    # STEP 1: Train mmBERT with DEFAULT hyperparameters
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 1: Training mmBERT with DEFAULT Hyperparameters")
    print("="*80)
    print("⚠️  Using same hyperparameters as original comparison for fair baseline")

    # Default config from original comparison
    mmbert_default_config = HyperparameterConfig(
        learning_rate=3e-5,
        batch_size=16,
        num_epochs=5,
        weight_decay=0.01,
        warmup_ratio=0.1
    )

    print(f"Default config: {mmbert_default_config}")

    mmbert_trainer, mmbert_metrics, mmbert_preds, mmbert_true = train_classifier_with_config(
        train_df=train_df,
        test_df=test_df,
        config=mmbert_default_config,
        model_type="mmbert",
        output_dir="./mmbert_classifier_default"
    )

    results['mmbert'] = {
        'name': 'mmBERT',
        'model_name': 'jhu-clsp/mmBERT-base',
        'hyperparameters': mmbert_default_config.to_dict(),
        'hyperparameter_optimization': 'None (using default)',
        'accuracy': mmbert_metrics['eval_accuracy'],
        'precision': mmbert_metrics['eval_precision'],
        'recall': mmbert_metrics['eval_recall'],
        'f1': mmbert_metrics['eval_f1'],
        'predictions': mmbert_preds.tolist(),
        'true_labels': mmbert_true.tolist()
    }

    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ========================================================================
    # STEP 2: Optimize ModernBERT hyperparameters
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 2: Optimizing ModernBERT Hyperparameters")
    print("="*80)

    modernbert_best_config, modernbert_search_results = optimize_hyperparameters(
        train_subset,
        val_subset,
        model_type="modernbert",
        use_small_grid=use_small_grid,
        max_trials=max_trials_per_model
    )

    results['modernbert_hyperparam_search'] = modernbert_search_results

    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ========================================================================
    # STEP 3: Train ModernBERT with best hyperparameters on full train set
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 3: Training ModernBERT with OPTIMIZED Hyperparameters (Full Train Set)")
    print("="*80)

    modernbert_trainer, modernbert_metrics, modernbert_preds, modernbert_true = train_classifier_with_config(
        train_df=train_df,
        test_df=test_df,
        config=modernbert_best_config,
        model_type="modernbert",
        output_dir="./modernbert_classifier_optimized"
    )

    results['modernbert'] = {
        'name': 'ModernBERT',
        'model_name': 'answerdotai/ModernBERT-base',
        'best_hyperparameters': modernbert_best_config.to_dict(),
        'hyperparameter_optimization': 'Grid search completed',
        'accuracy': modernbert_metrics['eval_accuracy'],
        'precision': modernbert_metrics['eval_precision'],
        'recall': modernbert_metrics['eval_recall'],
        'f1': modernbert_metrics['eval_f1'],
        'predictions': modernbert_preds.tolist(),
        'true_labels': modernbert_true.tolist()
    }

    # ========================================================================
    # STEP 4: Statistical Comparison
    # ========================================================================
    print("\n" + "="*80)
    print("📊 COMPARATIVE ANALYSIS")
    print("="*80)
    print("mmBERT: DEFAULT hyperparameters")
    print("ModernBERT: OPTIMIZED hyperparameters")
    print("="*80)

    # Performance comparison
    print("\n1. Performance Metrics:")
    print(f"{'Metric':<15} {'mmBERT':<12} {'ModernBERT':<12} {'Difference':<12}")
    print("-" * 55)

    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        mmbert_val = results['mmbert'][metric]
        modernbert_val = results['modernbert'][metric]
        diff = modernbert_val - mmbert_val
        diff_str = f"{diff:+.4f}"

        print(f"{metric.capitalize():<15} {mmbert_val:<12.4f} {modernbert_val:<12.4f} {diff_str:<12}")

    # McNemar's test
    print("\n2. Statistical Significance (McNemar's Test):")

    mmbert_preds_arr = np.array(mmbert_preds)
    modernbert_preds_arr = np.array(modernbert_preds)
    true_labels = np.array(mmbert_true)

    # Contingency table
    both_correct = np.sum((mmbert_preds_arr == true_labels) & (modernbert_preds_arr == true_labels))
    only_mmbert = np.sum((mmbert_preds_arr == true_labels) & (modernbert_preds_arr != true_labels))
    only_modernbert = np.sum((mmbert_preds_arr != true_labels) & (modernbert_preds_arr == true_labels))
    both_wrong = np.sum((mmbert_preds_arr != true_labels) & (modernbert_preds_arr != true_labels))

    print(f"  Both correct: {both_correct}")
    print(f"  Only mmBERT correct: {only_mmbert}")
    print(f"  Only ModernBERT correct: {only_modernbert}")
    print(f"  Both wrong: {both_wrong}")

    if only_mmbert + only_modernbert > 0:
        mcnemar_stat = (abs(only_mmbert - only_modernbert) - 1)**2 / (only_mmbert + only_modernbert)
        mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, 1)

        print(f"\n  χ² statistic: {mcnemar_stat:.4f}")
        print(f"  p-value: {mcnemar_p:.4f}")

        if mcnemar_p < 0.05:
            winner = "ModernBERT" if only_modernbert > only_mmbert else "mmBERT"
            print(f"  ✅ Statistically significant difference (p < 0.05)")
            print(f"  🏆 {winner} performs significantly better")
        else:
            print(f"  ❌ No statistically significant difference (p ≥ 0.05)")

        results['statistical_test'] = {
            'mcnemar_statistic': float(mcnemar_stat),
            'p_value': float(mcnemar_p),
            'significant': mcnemar_p < 0.05,
            'contingency_table': {
                'both_correct': int(both_correct),
                'only_mmbert_correct': int(only_mmbert),
                'only_modernbert_correct': int(only_modernbert),
                'both_wrong': int(both_wrong)
            }
        }
    else:
        print("\n  ⚠️  Cannot compute McNemar's test (no disagreements)")
        results['statistical_test'] = None

    # Error analysis
    print("\n3. Error Analysis:")

    mmbert_errors = mmbert_preds_arr != true_labels
    modernbert_errors = modernbert_preds_arr != true_labels

    mmbert_fp = np.sum((mmbert_preds_arr == 1) & (true_labels == 0))
    mmbert_fn = np.sum((mmbert_preds_arr == 0) & (true_labels == 1))
    modernbert_fp = np.sum((modernbert_preds_arr == 1) & (true_labels == 0))
    modernbert_fn = np.sum((modernbert_preds_arr == 0) & (true_labels == 1))

    print(f"  mmBERT:")
    print(f"    Total errors: {mmbert_errors.sum()}")
    print(f"    False Positives: {mmbert_fp}")
    print(f"    False Negatives: {mmbert_fn}")

    print(f"  ModernBERT:")
    print(f"    Total errors: {modernbert_errors.sum()}")
    print(f"    False Positives: {modernbert_fp}")
    print(f"    False Negatives: {modernbert_fn}")

    results['error_analysis'] = {
        'mmbert': {
            'total_errors': int(mmbert_errors.sum()),
            'false_positives': int(mmbert_fp),
            'false_negatives': int(mmbert_fn)
        },
        'modernbert': {
            'total_errors': int(modernbert_errors.sum()),
            'false_positives': int(modernbert_fp),
            'false_negatives': int(modernbert_fn)
        }
    }

    # Convert to serializable format
    def convert_to_serializable(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj

    serializable_results = convert_to_serializable(results)

    # Save results
    results_path = "./modernbert_optimized_comparison_results.json"
    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)

    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated files:")
    print("  📁 ./mmbert_classifier_default/final_model/ - mmBERT (default hyperparams)")
    print("  📁 ./modernbert_classifier_optimized/final_model/ - ModernBERT (optimized)")
    print("  📄 ./modernbert_optimized_comparison_results.json - Complete results")
    print("\nKey Findings:")
    print(f"  mmBERT F1: {results['mmbert']['f1']:.4f} (default: {mmbert_default_config})")
    print(f"  ModernBERT F1: {results['modernbert']['f1']:.4f} (optimized: {modernbert_best_config})")

    # Calculate improvement
    f1_improvement = results['modernbert']['f1'] - results['mmbert']['f1']
    if f1_improvement > 0:
        print(f"\n  📈 ModernBERT improved by {f1_improvement:.4f} ({f1_improvement/results['mmbert']['f1']*100:.2f}%) with optimization")
    else:
        print(f"\n  📉 ModernBERT still {abs(f1_improvement):.4f} behind mmBERT even with optimization")

    if results.get('statistical_test') and results['statistical_test']['significant']:
        winner = "ModernBERT" if results['modernbert']['f1'] > results['mmbert']['f1'] else "mmBERT"
        print(f"  🏆 Winner: {winner} (statistically significant, p < 0.05)")
    else:
        print(f"  🤝 No statistically significant difference between models")

    return results


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    import sys

    # Configuration
    excel_path = "/content/drive/MyDrive/RA/merged_data_1.xlsx"
    use_small_grid = True  # Set to False for exhaustive search
    max_trials = None  # Set to a number (e.g., 10) to limit trials

    # Run optimization (only ModernBERT)
    results = main_with_optimization(
        excel_path=excel_path,
        use_small_grid=use_small_grid,
        max_trials_per_model=max_trials,
        run_robustness_tests=False  # Set to True if you want robustness tests
    )

    print("\n🎉 ModernBERT hyperparameter optimization completed!")
    print("Check './modernbert_optimized_comparison_results.json' for detailed results.")