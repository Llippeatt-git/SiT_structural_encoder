'''
Persistent experiment log.

Every training run (reconstruction_pipeline_v2.py) and every test/export run
(recon_save_as_gifti.py) appends ONE row to experiment_log.csv.
Rows are appended even when a run crashes or is killed by SLURM (status is then
"failed" or "interrupted"), so the log shows every attempt, not only successes.

Nested record fields are flattened into dotted column names (e.g. `hparams.LR`,
`metrics.val_loss`). When a run adds a column that the file does not have yet, the
file is rewritten with the wider header; older rows get empty cells for it.

Default location: experiment_log.csv at the repo root. Override with
`logging.experiment_log: /some/path.csv` in the config (a .json/.jsonl path from an
older config is switched to .csv automatically).

Read it back with:
    import pandas as pd
    df = pd.read_csv('experiment_log.csv')
'''

import csv
import json
import math
import os
import signal
import socket
from datetime import datetime

try:
    import fcntl  # POSIX only; used to stop concurrent SLURM jobs interleaving rows
except ImportError:
    fcntl = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOG_PATH = os.path.join(REPO_ROOT, 'experiment_log.csv')


def _clean(value):
    '''Make numpy/torch scalars plain Python values and NaN/inf -> None (empty CSV cell).'''
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, 'item') and callable(value.item):  # numpy / torch scalar
        try:
            value = value.item()
        except (ValueError, RuntimeError):
            return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def hparam_summary(config):
    '''The hyperparameters worth comparing across runs (full config stays in hparams.yml).'''
    tr = config.get('training', {}) or {}
    tf = config.get('transformer', {}) or {}
    sched = config.get('scheduler', {}) or {}
    optimiser = (config.get('optimisation', {}) or {}).get('optimiser')
    return {
        'LR': tr.get('LR'),
        'bs': tr.get('bs'),
        'epochs': tr.get('epochs'),
        'loss': tr.get('loss'),
        'seed': tr.get('seed'),
        'grad_clip': tr.get('grad_clip'),
        'optimiser': optimiser,
        'weight_decay': (config.get(optimiser, {}) or {}).get('weight_decay') if optimiser else None,
        'scheduler': sched.get('name'),
        'warmup_epochs': sched.get('warmup_epochs'),
        'min_lr': sched.get('min_lr'),
        'dim': tf.get('dim'),
        'depth': tf.get('depth'),
        'dec_depth': tf.get('dec_depth'),
        'heads': tf.get('heads'),
        'mlp_dim': tf.get('mlp_dim'),
        'latent_dim': tf.get('latent_dim'),
        'pool': tf.get('pool'),
        'dropout': tf.get('dropout'),
        'ico_res': (config.get('mesh_resolution', {}) or {}).get('ico_res'),
        'ico_down_res': (config.get('mesh_resolution', {}) or {}).get('ico_down_res'),
        'data_path': (config.get('data', {}) or {}).get('path_to_workdir'),
    }


def _flatten(record, prefix=''):
    '''{'hparams': {'LR': 1e-4}} -> {'hparams.LR': 1e-4}. Lists are stored as JSON text.'''
    flat = {}
    for key, value in record.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict):
            flat.update(_flatten(value, prefix=f'{name}.'))
        elif isinstance(value, list):
            flat[name] = json.dumps(value)
        else:
            flat[name] = value
    return flat


def _csv_path(log_path):
    root, ext = os.path.splitext(log_path)
    return root + '.csv' if ext.lower() in ('.json', '.jsonl') else log_path


def log_experiment(record, log_path=None):
    '''
    Append one record as a CSV row. Never raises: a logging failure must not
    hide the real result or error of the run, so problems are only printed.
    '''
    log_path = _csv_path(log_path or DEFAULT_LOG_PATH)
    full = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'host': socket.gethostname(),
    }
    full.update(record)

    try:
        row = _flatten(_clean(full))
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, 'a+', newline='') as f:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                reader = csv.DictReader(f)
                header = list(reader.fieldnames or [])
                new_cols = [c for c in row if c not in header]
                if header and new_cols:
                    # Widen the file: rewrite every existing row under the new header.
                    old_rows = list(reader)
                    header += new_cols
                    f.seek(0)
                    f.truncate()
                    writer = csv.DictWriter(f, fieldnames=header)
                    writer.writeheader()
                    writer.writerows(old_rows)
                else:
                    header = header or list(row)
                    writer = csv.DictWriter(f, fieldnames=header)
                    if f.tell() == 0 or os.fstat(f.fileno()).st_size == 0:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(f, fcntl.LOCK_UN)
        print(f'Experiment record appended to {log_path}')
    except Exception as e:  # noqa: BLE001
        print(f'WARNING: could not write experiment log to {log_path}: {type(e).__name__}: {e}')


def raise_on_sigterm():
    '''
    SLURM sends SIGTERM when a job hits its time limit or is scancel-ed. By default Python
    dies immediately; turning it into SystemExit lets `finally` blocks write the log record.
    '''
    def _handler(signum, frame):
        raise SystemExit(f'received signal {signum} (SLURM time limit or scancel?)')
    signal.signal(signal.SIGTERM, _handler)


def status_from_exception(exc):
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return 'interrupted'
    return 'failed'
