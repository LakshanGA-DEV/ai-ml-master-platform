"""Student scaffold: fill TODOs and rerun the unit tests."""
def rnn_states(xs, wx, wh, bias=0.0, h0=0.0, mask=None):
    # TODO: apply one shared recurrence; copy previous hidden state for masked tokens.
    raise NotImplementedError('Implement recurrent state calculation')

def gru_update(previous, candidate, retention_gate):
    # TODO: implement retention-gate convention from the README.
    raise NotImplementedError('Implement GRU update')

def masked_mse(preds, targets, valid):
    # TODO: only score valid entries and divide by their count.
    raise NotImplementedError('Implement masked loss')

def clip_global_norm(gradients,max_norm):
    # TODO: global L2 clip; preserve direction and handle zero vector.
    raise NotImplementedError('Implement clipping')
