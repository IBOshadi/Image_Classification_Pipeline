import json
import torch
from abc import abstractmethod
from datetime import datetime
from numpy import inf
from logger import WriterTensorboardX
import os
import time
import matplotlib.pyplot as plt
import psutil
from logger.training_log import append_training_log_row
from utils import get_git_commit_hash, get_git_status, write_json
from pathlib import Path


class BaseTrainer:
    """
    Base class for all trainers
    """
    def __init__(self, model, loss, metrics, optimizer, config):
        self.config = config
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])

        # setup GPU device if available, move model into configured device
        self.device, device_ids = self._prepare_device(config['n_gpu'])
        self.device_ids = device_ids
        self.model = model.to(self.device)
        if len(device_ids) > 1 and self.device.type == 'cuda':
            self.model = torch.nn.DataParallel(model, device_ids=device_ids)
        if self.device.type == 'cuda':
            for device_id in device_ids:
                torch.cuda.reset_peak_memory_stats(device_id)

        self.loss = loss
        self.metrics = metrics
        self.optimizer = optimizer

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        self.monitor = cfg_trainer.get('monitor', 'off')

        # configuration to monitor model performance and save best
        if self.monitor == 'off':
            self.mnt_mode = 'off'
            self.mnt_best = 0
        else:
            self.mnt_mode, self.mnt_metric = self.monitor.split()
            assert self.mnt_mode in ['min', 'max']

            self.mnt_best = inf if self.mnt_mode == 'min' else -inf
            self.early_stop = cfg_trainer.get('early_stop', inf)

        self.start_epoch = 1

        self.checkpoint_dir = config.save_dir
        # setup visualization writer instance
        self.writer = WriterTensorboardX(config.log_dir, self.logger, cfg_trainer['tensorboardX'])

        # ========== Lists for plotting curves ==========
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_checkpoint_size_bytes = None
        self.best_model_weights_bytes = None
        self.best_model_epoch = None
        self.peak_process_ram_bytes = 0
        self.peak_device_memory_allocated_bytes = 0
        self.peak_device_memory_reserved_bytes = 0
        self.peak_device_driver_memory_bytes = 0
        self.process = psutil.Process()
        self._record_peak_memory()
        # ===============================================

        if config.resume is not None:
            self._resume_checkpoint(config.resume)
            best_checkpoint = Path(self.checkpoint_dir) / 'model_best.pth'
            if best_checkpoint.is_file():
                self.best_checkpoint_size_bytes = best_checkpoint.stat().st_size
                self.best_model_weights_bytes = self._model_weights_size_bytes()

    @abstractmethod
    def _train_epoch(self, epoch):
        """
        Training logic for an epoch
        :param epoch: Current epoch number
        """
        raise NotImplementedError

    def _save_curves(self):
        """Save training curves as images"""
        if len(self.train_losses) == 0:
            self.logger.warning("No metrics recorded to plot curves.")
            return

        epochs = range(1, len(self.train_losses) + 1)

        # ----- Loss Curve -----
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        if len(self.val_losses) > 0:
            plt.plot(epochs, self.val_losses, 'r-', label='Val Loss')
        plt.title('Training & Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.checkpoint_dir, 'loss_curve.png'), dpi=150)
        plt.close()

        # ----- Accuracy Curve -----
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.train_accuracies, 'b-', label='Train Accuracy')
        if len(self.val_accuracies) > 0:
            plt.plot(epochs, self.val_accuracies, 'r-', label='Val Accuracy')
        plt.title('Training & Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.checkpoint_dir, 'accuracy_curve.png'), dpi=150)
        plt.close()

        self.logger.info(f"Curves saved to {self.checkpoint_dir}")

    def _append_training_log(self, run_metadata, epoch_log):
        """Append one completed epoch to the repository-wide training CSV."""
        config = self.config.config
        optimizer_config = config.get('optimizer', {})
        data_args = config.get('data_processing', {}).get('args', {})
        row = {
            'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'run_type': 'training',
            'run_id': str(Path(self.checkpoint_dir)),
            'seed': run_metadata['seed'],
            'experiment_name': run_metadata['experiment_name'],
            'architecture': run_metadata['arch'],
            'freeze_strategy': run_metadata['freeze_strategy'],
            'commit_hash': run_metadata['commit_hash'],
            'git_dirty_at_start': run_metadata['git_dirty_at_start'],
            'checkpoint_path': '',
            'epoch': epoch_log['epoch'],
            'epochs_configured': run_metadata['epochs_configured'],
            'optimizer': optimizer_config.get('type'),
            'learning_rate': self.optimizer.param_groups[0].get('lr'),
            'loss_function': config.get('loss'),
            'batch_size': data_args.get('batch_size'),
            'augmentation': data_args.get('augmentation', 'combined'),
            'training_loss': epoch_log.get('loss'),
            'training_accuracy': epoch_log.get('accuracy'),
            'training_seconds': epoch_log.get('training_seconds'),
            'validation_loss': epoch_log.get('val_loss'),
            'validation_accuracy': epoch_log.get('val_accuracy'),
            'validation_seconds': epoch_log.get('validation_seconds'),
            'epoch_training_seconds': epoch_log.get('epoch_training_seconds'),
            'epoch_validation_seconds': epoch_log.get('epoch_validation_seconds'),
            'epoch_elapsed_seconds': epoch_log.get('epoch_elapsed_seconds'),
            'epoch_seconds': epoch_log.get('epoch_seconds'),
            'run_elapsed_seconds': epoch_log.get('run_elapsed_seconds'),
            'loss': epoch_log.get('loss'),
            'accuracy': epoch_log.get('accuracy'),
            'val_loss': epoch_log.get('val_loss'),
            'val_accuracy': epoch_log.get('val_accuracy'),
            'test_seconds': '',
            'testing_loss': '',
            'testing_accuracy': '',
            'overall_accuracy': '',
            'macro_precision': '',
            'macro_recall': '',
            'macro_f1_score': '',
            'weighted_precision': '',
            'weighted_recall': '',
            'weighted_f1_score': '',
            'macro_auc_roc': '',
            'test_elapsed_seconds': '',
            'inference_seconds': '',
            'inference_time_seconds': '',
            'model_forward_pass_time_seconds': '',
            'inference_ms_per_image': '',
            'mean_forward_pass_time_ms_per_image': '',
            'images_evaluated': '',
            'best_model_weights_bytes': '',
            'best_model_weights_mb': '',
            'best_checkpoint_bytes': '',
            'best_checkpoint_mb': '',
            'peak_process_ram_bytes': epoch_log.get('peak_process_ram_bytes'),
            'peak_process_ram_mb': epoch_log.get('peak_process_ram_mb'),
            'peak_device_memory_allocated_bytes': epoch_log.get(
                'peak_device_memory_allocated_bytes'
            ) if epoch_log.get('peak_device_memory_allocated_bytes') is not None else '',
            'peak_device_memory_allocated_mb': epoch_log.get(
                'peak_device_memory_allocated_mb'
            ) if epoch_log.get('peak_device_memory_allocated_mb') is not None else '',
            'peak_device_memory_reserved_bytes': epoch_log.get(
                'peak_device_memory_reserved_bytes'
            ) if epoch_log.get('peak_device_memory_reserved_bytes') is not None else '',
            'peak_device_memory_reserved_mb': epoch_log.get(
                'peak_device_memory_reserved_mb'
            ) if epoch_log.get('peak_device_memory_reserved_mb') is not None else '',
            'peak_device_driver_memory_bytes': epoch_log.get(
                'peak_device_driver_memory_bytes'
            ) if epoch_log.get('peak_device_driver_memory_bytes') is not None else '',
            'peak_device_driver_memory_mb': epoch_log.get(
                'peak_device_driver_memory_mb'
            ) if epoch_log.get('peak_device_driver_memory_mb') is not None else '',
            'memory_device': epoch_log.get('memory_device'),
            'memory_sampling': epoch_log.get('memory_sampling'),
            'test_samples': '',
            'test_loss': '',
            'test_accuracy': '',
            'metrics_json': json.dumps(epoch_log, sort_keys=True),
        }
        append_training_log_row(row)

    def _record_peak_memory(self):
        """Track process RAM and accelerator memory high-water marks."""
        peak_rss_bytes = self.process.memory_info().rss
        self.peak_process_ram_bytes = max(
            self.peak_process_ram_bytes, peak_rss_bytes
        )

        if self.device.type == 'cuda':
            self.peak_device_memory_allocated_bytes = sum(
                torch.cuda.max_memory_allocated(device_id)
                for device_id in self.device_ids
            )
            self.peak_device_memory_reserved_bytes = sum(
                torch.cuda.max_memory_reserved(device_id)
                for device_id in self.device_ids
            )
        elif self.device.type == 'mps':
            self.peak_device_memory_allocated_bytes = max(
                self.peak_device_memory_allocated_bytes,
                torch.mps.current_allocated_memory(),
            )
            self.peak_device_driver_memory_bytes = max(
                self.peak_device_driver_memory_bytes,
                torch.mps.driver_allocated_memory(),
            )

    def _memory_metrics(self):
        """Return run memory high-water marks in bytes and MiB."""
        mebibyte = 1024 ** 2
        if self.device.type == 'cuda':
            sampling = (
                'Process RSS sampled after each batch; PyTorch CUDA allocator high-water marks '
                'across configured GPUs'
            )
        elif self.device.type == 'mps':
            sampling = (
                'Process RSS sampled after each batch; highest MPS allocated and driver memory '
                'sampled after each batch'
            )
        else:
            sampling = 'Process RSS sampled after each batch during this run'
        metrics = {
            'memory_device': str(self.device),
            'memory_sampling': sampling,
            'peak_process_ram_bytes': self.peak_process_ram_bytes,
            'peak_process_ram_mb': self.peak_process_ram_bytes / mebibyte,
            'peak_device_memory_allocated_bytes': None,
            'peak_device_memory_allocated_mb': None,
            'peak_device_memory_reserved_bytes': None,
            'peak_device_memory_reserved_mb': None,
            'peak_device_driver_memory_bytes': None,
            'peak_device_driver_memory_mb': None,
        }
        if self.device.type == 'cuda':
            metrics.update({
                'peak_device_memory_allocated_bytes':
                    self.peak_device_memory_allocated_bytes,
                'peak_device_memory_allocated_mb':
                    self.peak_device_memory_allocated_bytes / mebibyte,
                'peak_device_memory_reserved_bytes':
                    self.peak_device_memory_reserved_bytes,
                'peak_device_memory_reserved_mb':
                    self.peak_device_memory_reserved_bytes / mebibyte,
            })
        elif self.device.type == 'mps':
            metrics.update({
                'peak_device_memory_allocated_bytes':
                    self.peak_device_memory_allocated_bytes,
                'peak_device_memory_allocated_mb':
                    self.peak_device_memory_allocated_bytes / mebibyte,
                'peak_device_driver_memory_bytes':
                    self.peak_device_driver_memory_bytes,
                'peak_device_driver_memory_mb':
                    self.peak_device_driver_memory_bytes / mebibyte,
            })
        return metrics

    def _model_weights_size_bytes(self):
        """Return the raw tensor storage size of model parameters and buffers."""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in self.model.state_dict().values()
        )

    def train(self, trial=None):
        """
        Full training logic
        """
        not_improved_count = 0
        commit_hash = get_git_commit_hash()
        git_status = get_git_status()
        if commit_hash is None:
            self.logger.warning(
                "No Git commit is available; continuing training without commit provenance."
            )
        if git_status is None:
            self.logger.warning(
                "Git worktree status is unavailable; git_dirty_at_start will be null."
            )
        metrics_path = Path(self.checkpoint_dir) / 'metrics.json'
        run_metadata = {
            'commit_hash': commit_hash,
            'git_dirty_at_start': None if git_status is None else bool(git_status),
            'seed': self.config.config.get('seed', 42),
            'experiment_name': self.config.config.get('name'),
            'arch': self.config.config.get('arch', {}).get('type'),
            'loss_function': self.config.config.get('loss'),
            'augmentation': self.config.config.get(
                'data_processing', {}
            ).get('args', {}).get('augmentation', 'combined'),
            'freeze_strategy': self.config.config.get('freeze_strategy', 'none'),
            'epochs_configured': self.epochs,
            'status': 'running',
            'epoch_metrics': [],
        }
        write_json(run_metadata, metrics_path)
        run_started_at = time.perf_counter()
        self._record_peak_memory()
        cumulative_training_seconds = 0.0
        cumulative_validation_seconds = 0.0
        cumulative_epoch_seconds = 0.0

        for epoch in range(self.start_epoch, self.epochs + 1):
            epoch_started_at = time.perf_counter()
            result = self._train_epoch(epoch)
            result['epoch_elapsed_seconds'] = time.perf_counter() - epoch_started_at

            # save logged informations into log dict
            log = {'epoch': epoch}
            for key, value in result.items():
                if key == 'metrics':
                    log.update({mtr.__name__: value[i] for i, mtr in enumerate(self.metrics)})
                elif key == 'val_metrics':
                    log.update({'val_' + mtr.__name__: value[i] for i, mtr in enumerate(self.metrics)})
                else:
                    log[key] = value

            epoch_training_seconds = log.get('training_seconds', 0.0)
            epoch_validation_seconds = log.get('validation_seconds', 0.0)
            cumulative_training_seconds += epoch_training_seconds
            cumulative_validation_seconds += epoch_validation_seconds
            cumulative_epoch_seconds += log['epoch_elapsed_seconds']
            log['epoch_training_seconds'] = epoch_training_seconds
            log['epoch_validation_seconds'] = epoch_validation_seconds
            log['epoch_seconds'] = cumulative_epoch_seconds
            log['training_seconds'] = cumulative_training_seconds
            log['validation_seconds'] = cumulative_validation_seconds
            log['run_elapsed_seconds'] = time.perf_counter() - run_started_at
            self._record_peak_memory()
            log.update(self._memory_metrics())

            # print logged informations to the screen
            for key, value in log.items():
                self.logger.info('    {:15s}: {}'.format(str(key), value))

            run_metadata['epoch_metrics'].append(log)
            write_json(run_metadata, metrics_path)
            self._append_training_log(run_metadata, log)

            if trial is not None:
                trial.report(log['val_accuracy'], step=epoch)
                if trial.should_prune():
                    import optuna
                    raise optuna.TrialPruned()

            # ========== Record metrics for curves ==========
            self.train_losses.append(log.get('loss', 0))
            self.train_accuracies.append(log.get('accuracy', 0))

            if 'val_loss' in log:
                self.val_losses.append(log['val_loss'])
            if 'val_accuracy' in log:
                self.val_accuracies.append(log['val_accuracy'])
            # ===============================================

            # evaluate model performance according to configured metric, save best checkpoint as model_best
            best = False
            if self.mnt_mode != 'off':
                try:
                    improved = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.mnt_best) or \
                               (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.mnt_best)
                except KeyError:
                    self.logger.warning("Warning: Metric '{}' is not found. "
                                        "Model performance monitoring is disabled.".format(self.mnt_metric))
                    self.mnt_mode = 'off'
                    improved = False
                    not_improved_count = 0

                if improved:
                    self.mnt_best = log[self.mnt_metric]
                    if trial is not None:
                        trial.set_user_attr('best_epoch', epoch)
                    not_improved_count = 0
                    best = True
                else:
                    not_improved_count += 1

                if not_improved_count > self.early_stop:
                    self.logger.info("Validation performance didn't improve for {} epochs. "
                                     "Training stops.".format(self.early_stop))
                    break

            # Always save best model when it improves
            if best:
                self._save_checkpoint(epoch, save_best=True)

            # Also save periodic checkpoints
            if epoch % self.save_period == 0:
                self._save_checkpoint(epoch, save_best=False)

        # Save curves only once at the end of training
        self._save_curves()
        run_metadata['status'] = 'completed'
        run_metadata['epochs_completed'] = len(run_metadata['epoch_metrics'])
        run_metadata['monitor_best'] = self.mnt_best
        self._record_peak_memory()
        run_summary = {
            'training_seconds': cumulative_training_seconds,
            'validation_seconds': cumulative_validation_seconds,
            'epoch_seconds': cumulative_epoch_seconds,
            'run_elapsed_seconds': time.perf_counter() - run_started_at,
            'best_model_epoch': self.best_model_epoch,
            'best_model_weights_bytes': self.best_model_weights_bytes,
            'best_model_weights_mb': (
                None if self.best_model_weights_bytes is None
                else self.best_model_weights_bytes / (1024 ** 2)
            ),
            'best_checkpoint_bytes': self.best_checkpoint_size_bytes,
            'best_checkpoint_mb': (
                None if self.best_checkpoint_size_bytes is None
                else self.best_checkpoint_size_bytes / (1024 ** 2)
            ),
        }
        run_summary.update(self._memory_metrics())
        run_metadata['run_summary'] = run_summary
        write_json(run_metadata, metrics_path)
        append_training_log_row({
            'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'run_type': 'training_summary',
            'run_id': str(Path(self.checkpoint_dir)),
            'seed': run_metadata['seed'],
            'experiment_name': run_metadata['experiment_name'],
            'architecture': run_metadata['arch'],
            'loss_function': run_metadata['loss_function'],
            'augmentation': run_metadata['augmentation'],
            'freeze_strategy': run_metadata['freeze_strategy'],
            'commit_hash': run_metadata['commit_hash'],
            'git_dirty_at_start': run_metadata['git_dirty_at_start'],
            'epochs_configured': run_metadata['epochs_configured'],
            'training_seconds': cumulative_training_seconds,
            'validation_seconds': cumulative_validation_seconds,
            'epoch_seconds': cumulative_epoch_seconds,
            'run_elapsed_seconds': run_metadata['run_summary']['run_elapsed_seconds'],
            'checkpoint_path': (
                str(self.checkpoint_dir / 'model_best.pth')
                if self.best_checkpoint_size_bytes is not None else ''
            ),
            'best_model_weights_bytes': self.best_model_weights_bytes
                if self.best_model_weights_bytes is not None else '',
            'best_model_weights_mb': run_summary['best_model_weights_mb']
                if run_summary['best_model_weights_mb'] is not None else '',
            'best_checkpoint_bytes': self.best_checkpoint_size_bytes
                if self.best_checkpoint_size_bytes is not None else '',
            'best_checkpoint_mb': run_summary['best_checkpoint_mb']
                if run_summary['best_checkpoint_mb'] is not None else '',
            'peak_process_ram_bytes': run_summary['peak_process_ram_bytes'],
            'peak_process_ram_mb': run_summary['peak_process_ram_mb'],
            'peak_device_memory_allocated_bytes':
                run_summary['peak_device_memory_allocated_bytes']
                if run_summary['peak_device_memory_allocated_bytes'] is not None else '',
            'peak_device_memory_allocated_mb':
                run_summary['peak_device_memory_allocated_mb']
                if run_summary['peak_device_memory_allocated_mb'] is not None else '',
            'peak_device_memory_reserved_bytes':
                run_summary['peak_device_memory_reserved_bytes']
                if run_summary['peak_device_memory_reserved_bytes'] is not None else '',
            'peak_device_memory_reserved_mb':
                run_summary['peak_device_memory_reserved_mb']
                if run_summary['peak_device_memory_reserved_mb'] is not None else '',
            'peak_device_driver_memory_bytes':
                run_summary['peak_device_driver_memory_bytes']
                if run_summary['peak_device_driver_memory_bytes'] is not None else '',
            'peak_device_driver_memory_mb':
                run_summary['peak_device_driver_memory_mb']
                if run_summary['peak_device_driver_memory_mb'] is not None else '',
            'memory_device': run_summary['memory_device'],
            'memory_sampling': run_summary['memory_sampling'],
            'metrics_json': json.dumps(run_metadata['run_summary'], sort_keys=True),
        })
        return self.mnt_best

    def _prepare_device(self, n_gpu_use):
        """
        setup GPU device if available (supports CUDA and MPS), move model into configured device
        """
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            list_ids = []
            self.logger.info("Using Mac GPU (MPS)")
        elif torch.cuda.is_available() and n_gpu_use > 0:
            n_gpu = torch.cuda.device_count()
            if n_gpu_use > n_gpu:
                self.logger.warning(f"Warning: Requested {n_gpu_use} GPUs but only {n_gpu} available.")
                n_gpu_use = n_gpu
            device = torch.device('cuda:0')
            list_ids = list(range(n_gpu_use))
            self.logger.info(f"Using CUDA GPU(s): {list_ids}")
        else:
            device = torch.device('cpu')
            list_ids = []
            self.logger.info("Using CPU")

        return device, list_ids

    def _save_checkpoint(self, epoch, save_best=False):
        """
        Saving checkpoints
        """
        arch = type(self.model).__name__
        state = {
            'arch': arch,
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'monitor_best': self.mnt_best,
            'config': self.config
        }
        filename = str(self.checkpoint_dir / 'checkpoint-epoch{}.pth'.format(epoch))
        torch.save(state, filename)
        self.logger.info("Saving checkpoint: {} ...".format(filename))
        if save_best:
            best_path = str(self.checkpoint_dir / 'model_best.pth')
            torch.save(state, best_path)
            self.best_checkpoint_size_bytes = Path(best_path).stat().st_size
            self.best_model_weights_bytes = self._model_weights_size_bytes()
            self.best_model_epoch = epoch
            self.logger.info("Saving current best: model_best.pth ...")

    def _resume_checkpoint(self, resume_path):
        """
        Resume from saved checkpoints
        """
        resume_path = str(resume_path)
        self.logger.info("Loading checkpoint: {} ...".format(resume_path))
        checkpoint = torch.load(resume_path, weights_only=False)
        self.start_epoch = checkpoint['epoch'] + 1
        self.mnt_best = checkpoint['monitor_best']

        if checkpoint['config']['arch'] != self.config['arch']:
            self.logger.warning("Warning: Architecture configuration given in config file is different from that of "
                                "checkpoint. This may yield an exception while state_dict is being loaded.")
        self.model.load_state_dict(checkpoint['state_dict'])

        if checkpoint['config']['optimizer']['type'] != self.config['optimizer']['type']:
            self.logger.warning("Warning: Optimizer type given in config file is different from that of checkpoint. "
                                "Optimizer parameters not being resumed.")
        else:
            self.optimizer.load_state_dict(checkpoint['optimizer'])

        self.logger.info("Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))