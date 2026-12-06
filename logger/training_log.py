import csv
import os
from pathlib import Path


TRAINING_LOG_PATH = Path(__file__).resolve().parents[1] / 'training_log.csv'
REMOVED_TRAINING_LOG_FIELDS = {
    'loss_curve_image',
    'accuracy_curve_image',
    'confusion_matrix_image',
    'classification_report_image',
}
TRAINING_LOG_FIELDS = [
    'recorded_at',
    'run_type',
    'run_id',
    'seed',
    'experiment_name',
    'architecture',
    'freeze_strategy',
    'commit_hash',
    'git_dirty_at_start',
    'checkpoint_path',
    'epoch',
    'epochs_configured',
    'optimizer',
    'learning_rate',
    'loss_function',
    'batch_size',
    'augmentation',
    'training_loss',
    'training_accuracy',
    'training_seconds',
    'validation_loss',
    'validation_accuracy',
    'validation_seconds',
    'testing_loss',
    'testing_accuracy',
    'overall_accuracy',
    'macro_precision',
    'macro_recall',
    'macro_f1_score',
    'weighted_precision',
    'weighted_recall',
    'weighted_f1_score',
    'macro_auc_roc',
    'test_elapsed_seconds',
    'inference_time_seconds',
    'model_forward_pass_time_seconds',
    'mean_forward_pass_time_ms_per_image',
    'images_evaluated',
    'epoch_training_seconds',
    'epoch_validation_seconds',
    'epoch_elapsed_seconds',
    'epoch_seconds',
    'run_elapsed_seconds',
    'loss',
    'accuracy',
    'val_loss',
    'val_accuracy',
    'test_seconds',
    'inference_seconds',
    'inference_ms_per_image',
    'best_model_weights_bytes',
    'best_model_weights_mb',
    'best_checkpoint_bytes',
    'best_checkpoint_mb',
    'peak_process_ram_bytes',
    'peak_process_ram_mb',
    'peak_device_memory_allocated_bytes',
    'peak_device_memory_allocated_mb',
    'peak_device_memory_reserved_bytes',
    'peak_device_memory_reserved_mb',
    'peak_device_driver_memory_bytes',
    'peak_device_driver_memory_mb',
    'memory_device',
    'memory_sampling',
    'automl_seconds',
    'test_samples',
    'test_loss',
    'test_accuracy',
    'metrics_json',
]


def append_training_log_row(row):
    """Append a training or testing record, upgrading older CSV headers safely."""
    TRAINING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(TRAINING_LOG_FIELDS)

    if TRAINING_LOG_PATH.is_file() and TRAINING_LOG_PATH.stat().st_size:
        with TRAINING_LOG_PATH.open('r', newline='', encoding='utf-8') as log_file:
            reader = csv.DictReader(log_file)
            existing_fields = reader.fieldnames or []
            existing_rows = list(reader)

        fieldnames.extend(
            field for field in existing_fields
            if field not in fieldnames and field not in REMOVED_TRAINING_LOG_FIELDS
        )
        if existing_fields != fieldnames:
            temporary_path = TRAINING_LOG_PATH.with_suffix('.csv.tmp')
            with temporary_path.open('w', newline='', encoding='utf-8') as log_file:
                writer = csv.DictWriter(log_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(
                    {
                        field: row.get(field, '')
                        for field in fieldnames
                    }
                    for row in existing_rows
                )
            os.replace(temporary_path, TRAINING_LOG_PATH)

    with TRAINING_LOG_PATH.open('a', newline='', encoding='utf-8') as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        if log_file.tell() == 0:
            writer.writeheader()
        writer.writerow({
            key: value
            for key, value in row.items()
            if key not in REMOVED_TRAINING_LOG_FIELDS
        })
        log_file.flush()


def synchronize_device(device):
    """Wait for queued accelerator work to finish when measuring elapsed time."""
    if device.type == 'cuda':
        import torch

        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        import torch

        torch.mps.synchronize()
