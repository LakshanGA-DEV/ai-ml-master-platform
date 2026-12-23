def pair_counts(corpus):
    # TODO: count all adjacent token pairs in each word.
    raise NotImplementedError

def merge_once(word,pair):
    # TODO: replace non-overlapping adjacent occurrences of the pair.
    raise NotImplementedError

def train_bpe(words,num_merges):
    # TODO: deterministic most-frequent adjacent-pair training with tie break.
    raise NotImplementedError

def encode_word(word,merges):
    # TODO: replay the frozen list of trained merges.
    raise NotImplementedError

def decode_word(tokens):
    # TODO: reconstruct the source word by concatenating subwords.
    raise NotImplementedError
