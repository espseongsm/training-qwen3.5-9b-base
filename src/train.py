from __future__ import annotations

from transformers import TrainingArguments

from src.callbacks import ProgressCallback
from src.config import TrainConfig
from src.data import SFTDataCollator, load_sft_datasets
from src.infer import save_sample_response
from src.model import load_model, load_tokenizer
from src.trainer import AccuracyTrainer, compute_token_accuracy, preprocess_logits_for_token_accuracy
from src.tui import TrainingDashboard
from src.utils import initialize_run, save_metrics


def run_training(config: TrainConfig) -> None:
    run_dir, logger = initialize_run(config)
    dashboard = TrainingDashboard(config.tui, config.run_name, run_dir)
    dashboard.start()

    try:
        logger.info("Loading tokenizer")
        dashboard.set_stage("loading tokenizer")
        tokenizer = load_tokenizer(config)

        logger.info("Preparing datasets")
        dashboard.set_stage("preparing datasets")
        train_dataset, eval_dataset = load_sft_datasets(config, tokenizer)
        logger.info("Train samples: %s", len(train_dataset))
        logger.info("Eval samples: %s", len(eval_dataset))

        logger.info("Loading model and applying LoRA")
        dashboard.set_stage("loading model")
        model = load_model(config)
        model.print_trainable_parameters()
        
        training_args = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"),
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            warmup_ratio=config.warmup_ratio,
            num_train_epochs=config.num_train_epochs,
            logging_strategy="steps",
            logging_steps=config.logging_steps,
            save_strategy="steps",
            save_steps=config.save_steps,
            eval_strategy="steps",
            eval_steps=config.eval_steps,
            save_total_limit=config.save_total_limit,
            optim="paged_adamw_8bit",
            bf16=config.precision == "bf16",
            fp16=config.precision == "fp16",
            gradient_checkpointing=config.gradient_checkpointing,
            report_to="tensorboard" if config.use_tensorboard else "none",
            remove_unused_columns=False,
            logging_dir=str(run_dir / "logs"),
            lr_scheduler_type="cosine",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            seed=config.seed,
        )

        trainer = AccuracyTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=SFTDataCollator(tokenizer),
            processing_class=tokenizer,
            callbacks=[ProgressCallback(logger, dashboard)],
            compute_metrics=compute_token_accuracy if config.token_accuracy else None,
            preprocess_logits_for_metrics=(
                preprocess_logits_for_token_accuracy if config.token_accuracy else None
            ),
            track_token_accuracy=config.token_accuracy,
        )

        logger.info("Starting training")
        dashboard.set_stage("training")
        trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
        logger.info("Training complete")

        logger.info("Saving adapter")
        dashboard.set_stage("saving adapter")
        adapter_dir = run_dir / "adapter"
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        logger.info("Running final evaluation")
        dashboard.set_stage("final evaluation")
        metrics = trainer.evaluate()
        save_metrics(metrics, run_dir)
        logger.info("Saved metrics to %s", run_dir / "metrics.json")

        if config.sample_prompt:
            sample_path = run_dir / "samples" / "sample_response.txt"
            logger.info("Generating sample response")
            dashboard.set_stage("generating sample")
            save_sample_response(
                model=trainer.model,
                tokenizer=tokenizer,
                prompt=config.sample_prompt,
                output_path=sample_path,
                max_new_tokens=config.max_new_tokens,
                system_prompt=config.sample_system_prompt,
            )
            logger.info("Saved sample response to %s", sample_path)
    except Exception as exc:
        dashboard.fail(str(exc))
        raise
    finally:
        dashboard.close()
