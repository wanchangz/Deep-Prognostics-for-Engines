"""C-MAPSS FD001 data handling shared by training and evaluation."""

import numpy as np
import pandas as pd


FEATURES = ['setting1', 'setting2', 'setting3'] + [f'sensor{i}' for i in range(1, 22)]
SEQUENCE_LENGTH = 50


def read_cycles(path):
    data = pd.read_csv(path, sep=r'\s+', header=None)
    columns = ['engine_id', 'cycle', *FEATURES]
    if data.shape[1] != len(columns) or data.isna().any().any():
        raise ValueError(f'{path} must have 26 values per engine cycle')
    data.columns = columns
    if data.duplicated(['engine_id', 'cycle']).any():
        raise ValueError(f'{path} contains duplicate engine cycles')
    return data.sort_values(['engine_id', 'cycle'])


def training_windows(data, length=SEQUENCE_LENGTH):
    """Label each window by the remaining cycles at its last observation."""
    sequences, targets = [], []
    for _, engine in data.groupby('engine_id'):
        values = engine[FEATURES].to_numpy(dtype=np.float32)
        cycles = engine['cycle'].to_numpy()
        for end in range(length, len(engine) + 1):
            sequences.append(values[end - length:end])
            targets.append(min(125, cycles[-1] - cycles[end - 1]))
    if not sequences:
        raise ValueError(f'No engine has at least {length} cycles')
    return np.stack(sequences), np.asarray(targets, dtype=np.float32)


def evaluation_windows(data, truth, length=SEQUENCE_LENGTH):
    """The row number in RUL_FD001.txt is the one-based engine ID."""
    engines = data.groupby('engine_id', sort=True)
    if list(engines.groups) != list(range(1, len(truth) + 1)):
        raise ValueError('Expected one RUL label per engine in engine ID order')
    sequences = []
    for _, engine in engines:
        values = engine[FEATURES].tail(length).to_numpy(dtype=np.float32)
        sequences.append(np.pad(values, ((length - len(values), 0), (0, 0))))
    return np.stack(sequences)
