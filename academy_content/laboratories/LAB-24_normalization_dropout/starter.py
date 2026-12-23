def layer_norm_rows(rows, eps=1e-5):
    # TODO: normalize independently along each row's feature axis.
    raise NotImplementedError

def batch_norm_features(rows, eps=1e-5):
    # TODO: normalize independently along each feature column of the training batch.
    raise NotImplementedError

def inverted_dropout(rows, p=0.5, seed=7, training=True):
    # TODO: deterministic RNG for tests, correct inverted scale, identity during evaluation.
    raise NotImplementedError

