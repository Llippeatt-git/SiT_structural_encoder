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
import io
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


### TODO: find the best configs to present for wandb later

def hparam_summary(config):
    '''The hyperparameters worth comparing across runs (full config stays in hparams.yml).'''
    tr = config.get('training', {}) or {}
    tf = config.get('transformer', {}) or {}
    sched = config.get('scheduler', {}) or {}
    optimiser = (config.get('optimisation', {}) or {}).get('optimiser')

    if config['transformer']['model'] == "SiT":
        return {
            'model' : tf.get('model'),
            'LR': tr.get('LR'),
            'bs': tr.get('bs'),
            'num_epochs': tr.get('epochs'),
            'loss': tr.get('loss'),
            'seed': tr.get('seed'),
            'grad_clip': tr.get('grad_clip'),
            'optimiser': optimiser,
            'weight_decay': (config.get(optimiser, {}) or {}).get('weight_decay') if optimiser else None,
            'scheduler': sched.get('name'),
            'warmup_epochs': sched.get('warmup_epochs'),
            'min_lr': sched.get('min_lr'),
            'bottleneck': tf.get('bottleneck'),
            'dim': tf.get('dim'),
            'depth': tf.get('depth'),
            'dec_depth': tf.get('dec_depth'),
            'heads': tf.get('heads'),
            'mlp_dim': tf.get('mlp_dim'),
            'latent_dim': tf.get('latent_dim'),
            'dropout': tf.get('dropout'),
            'ico_res': (config.get('mesh_resolution', {}) or {}).get('ico_res'),
            'ico_down_res': (config.get('mesh_resolution', {}) or {}).get('ico_down_res'),
            }
    if config['transformer']['model'] == "Samuel_SiT":
        return {
                'model' : tf.get('model'),
                'LR': tr.get('LR'),
                'bs': tr.get('bs'),
                'num_epochs': tr.get('epochs'),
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
                'heads': tf.get('heads'),
                'dim_head': tf.get('dim_head'),
                'dropout': tf.get('dropout'),
                'emb_dropout': tf.get('emb_dropout'),
                'ico_res': (config.get('mesh_resolution', {}) or {}).get('ico_res'),
                'ico_down_res': (config.get('mesh_resolution', {}) or {}).get('ico_down_res'),
                }
    if config['transformer']['model'] == "Lucas_SiT":
        return {
                'model' : tf.get('model'),
                'LR': tr.get('LR'),
                'bs': tr.get('bs'),
                'num_epochs': tr.get('epochs'),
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
                'heads': tf.get('heads'),
                'dim_head': tf.get('dim_head'),
                'dropout': tf.get('dropout'),
                'emb_dropout': tf.get('emb_dropout'),
                'decoder': tf.get('decoder', 'dense'),
                'bottleneck_k': tf.get('bottleneck_k'),
                'dec_depth': tf.get('dec_depth'),
                'ico_res': (config.get('mesh_resolution', {}) or {}).get('ico_res'),
                'ico_down_res': (config.get('mesh_resolution', {}) or {}).get('ico_down_res'),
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


def _read_log(f):
    '''
    Read the whole (locked) log into memory and parse it from there. csv must not iterate
    over `f` itself: iterating a text file with next() disables f.tell() until EOF, which
    raised "OSError: telling position disabled by next() call".
    '''
    f.seek(0)
    reader = csv.DictReader(io.StringIO(f.read(), newline=''))
    header = list(reader.fieldnames or [])
    return header, list(reader)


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
                header, old_rows = _read_log(f)
                new_cols = [c for c in row if c not in header]
                if header and new_cols:
                    # Widen the file: rewrite every existing row under the new header.
                    header += new_cols
                    f.seek(0)
                    f.truncate()
                    writer = csv.DictWriter(f, fieldnames=header)
                    writer.writeheader()
                    writer.writerows(old_rows)
                elif not header:
                    # empty (or header-less) file: start it with this record's columns
                    header = list(row)
                    f.seek(0)
                    f.truncate()
                    writer = csv.DictWriter(f, fieldnames=header)
                    writer.writeheader()
                else:
                    # same columns: plain append ('a+' writes always go to the end)
                    writer = csv.DictWriter(f, fieldnames=header)
                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(f, fcntl.LOCK_UN)
        print(f'Experiment record appended to {log_path}')
    except Exception as e:  # noqa: BLE001
        print(f'WARNING: could not write experiment log to {log_path}: {type(e).__name__}: {e}')


def update_experiment(match, updates, log_path=None):
    '''
    Add columns to an existing row instead of appending a new one, so post-hoc analysis
    (e.g. postgame_analysis.py) sits on the row of the run that produced it and the
    hparams are not repeated.

    match:   fields identifying the row, e.g. {'out_dir': '/abs/path'}. The LAST matching
             row is updated. If none matches, a new row with match + updates is appended.
    updates: nested dict, flattened like log_experiment (e.g. {'postgame': {'z_mae': 0.4}}
             -> column 'postgame.z_mae'). Each top-level key replaces its whole group of
             columns: old 'postgame.*' values not in this update are cleared.

    Never raises, like log_experiment.
    '''
    log_path = _csv_path(log_path or DEFAULT_LOG_PATH)
    try:
        match = _flatten(_clean(match))
        new_values = _flatten(_clean(updates))
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, 'a+', newline='') as f:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                header, rows = _read_log(f)

                target = None
                for row in reversed(rows):
                    if all(row.get(k) == ('' if v is None else str(v)) for k, v in match.items()):
                        target = row
                        break

                if target is None:
                    action = 'appended (no row matched {})'.format(match)
                    target = {
                        'timestamp': datetime.now().isoformat(timespec='seconds'),
                        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                        'host': socket.gethostname(),
                    }
                    target.update(match)
                    rows.append(target)
                else:
                    action = 'updated'

                # each top-level key of `updates` replaces its whole group, so a rerun
                # does not leave stale columns from the previous attempt
                for top in updates:
                    for col in list(target):
                        if col == str(top) or col.startswith(f'{top}.'):
                            target[col] = ''
                target.update(new_values)
                header += [c for c in target if c not in header]

                f.seek(0)
                f.truncate()
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writeheader()
                writer.writerows(rows)
                f.flush()
                os.fsync(f.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(f, fcntl.LOCK_UN)
        print(f'Experiment record {action} in {log_path}')
    except Exception as e:  # noqa: BLE001
        print(f'WARNING: could not update experiment log {log_path}: {type(e).__name__}: {e}')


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
