"""Forced alignment: fit a known stretch of text to the acoustic scores, frame by frame.

Reciters repeat themselves: they stop, go back a few words and read them again. So the path
through the text may jump from the end of any word back to the start of an earlier one, and
the result lists words in the order they were spoken, repeats included.
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .acoustic import BLANK, WORD_SEP
from .text import FILLER, LETTERS, Corpus

_NEG = -1e30
_LETTER_ID = {c: i + 1 for i, c in enumerate(LETTERS)}
BACK_WORDS = 40  # how far back a repeat may restart
JUMP_COST = 6.0  # log-probability paid for each jump back
_JUMP = 5


@dataclass(frozen=True, slots=True)
class Aligned:
    """One row per spoken word, in time order; a repeated word has several rows."""

    words: np.ndarray  # corpus word index, FILLER for a basmala that opens a surah
    first: np.ndarray  # frame of the word's first letter
    last: np.ndarray  # frame of the word's last letter
    second: np.ndarray  # frame of its second letter (its only letter's frame if it has one)
    penult: np.ndarray  # frame of its next-to-last letter
    whole: np.ndarray  # False where the stretch starts or stops inside the word
    restart: np.ndarray  # True where the reciter went back to this word
    confidence: np.ndarray  # typical probability the model gave the word's letters, 0 to 1
    letters: np.ndarray  # for each word, the frame at which each of its letters is first marked
    score: float  # mean log-probability per frame along the best path


def viterbi(
    log_probs: np.ndarray, tokens: np.ndarray, word_first: np.ndarray, word_last: np.ndarray,
    *, back_words: int = BACK_WORDS, jump_cost: float = JUMP_COST, free_ends: bool = False,
    other_cost: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:  # fmt: skip
    """Best CTC path through `tokens`, as the state occupied at each frame.

    State 2k+1 is token k and even states are blanks. Word separators may be skipped.
    `word_first` and `word_last` are the token positions of each word's first and last letter.

    With `free_ends` the path may begin at the start of any word and stop at the end of any
    word, for when the text given is wider than what was recited. With `other_cost`, speech
    that is not in the text (an isti'adha, a takbir, a slip) can sit between two words, at
    that many log-probability units per frame.
    """
    frames, n = log_probs.shape[0], tokens.shape[0]
    states = 2 * n + 1
    state_token = np.full(states, BLANK, dtype=np.int64)
    state_token[1::2] = tokens
    emit = log_probs[:, state_token]
    after_word = 2 * word_last + 2  # the blank that follows each word
    if other_cost is not None:
        emit = emit.copy()
        other = log_probs[:, 1:WORD_SEP].max(axis=1) - other_cost
        for state in (0, *after_word):
            emit[:, state] = np.maximum(emit[:, state], other)

    # Into a letter: from itself, the blank before it, the previous token if it differs, and
    # across an optional separator from the blank or the letter before that.
    odd = np.arange(1, states, 2)
    skip2 = np.zeros(states, dtype=bool)
    skip2[odd[1:]] = tokens[1:] != tokens[:-1]
    skip3 = np.zeros(states, dtype=bool)
    skip3[odd[1:]] = tokens[:-1] == WORD_SEP
    skip4 = np.zeros(states, dtype=bool)
    skip4[odd[2:]] = (tokens[1:-1] == WORD_SEP) & (tokens[2:] != tokens[:-2])

    # A word can be left from its last letter or from the blank, separator and blank after it.
    n_words = word_first.shape[0]
    enter = 2 * word_first + 1
    exits = np.minimum(2 * word_last[:, None] + 1 + np.arange(4)[None, :], states - 1)
    rows = np.arange(n_words)
    width = min(back_words, n_words)

    score = np.full(states, _NEG)
    score[0] = emit[0, 0]
    score[1] = emit[0, 1]
    if free_ends:
        score[enter] = emit[0, enter]
        score[after_word] = emit[0, after_word]
    back = np.zeros((frames, states), dtype=np.int8)
    jump_from = np.zeros((frames, n_words), dtype=np.int32) if width else None
    cand = np.full((6, states), _NEG)
    every = np.arange(states)
    for t in range(1, frames):
        cand[0] = score
        cand[1, 1:] = score[:-1]
        cand[2, 2:] = np.where(skip2[2:], score[:-2], _NEG)
        cand[3, 3:] = np.where(skip3[3:], score[:-3], _NEG)
        cand[4, 4:] = np.where(skip4[4:], score[:-4], _NEG)
        if width:
            leaving = score[exits]
            via = leaving.argmax(axis=1)
            best = np.concatenate([leaving[rows, via], np.full(width - 1, _NEG)])
            ahead = sliding_window_view(best, width).argmax(axis=1)  # which later word to come back from
            source = rows + ahead
            cand[_JUMP, enter] = best[source] - jump_cost
            jump_from[t] = exits[source, via[source]]
        choice = cand.argmax(axis=0)
        back[t] = choice
        score = cand[choice, every] + emit[t]

    finals = np.concatenate([2 * word_last + 1, after_word]) if free_ends else np.array([states - 2, states - 1])
    state = int(finals[score[finals].argmax()])
    total = float(score[state])
    word_of_enter = {int(s): w for w, s in enumerate(enter)}
    path = np.zeros(frames, dtype=np.int64)
    jumped = np.zeros(frames, dtype=bool)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        move = int(back[t, state])
        if move == _JUMP:
            jumped[t] = True
            state = int(jump_from[t, word_of_enter[state]])
        else:
            state -= move
    return path, jumped, total


def ragged(rows: list[np.ndarray]) -> np.ndarray:
    """An array holding one array per word, which numpy would otherwise try to make square."""
    out = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        out[i] = row
    return out


def _tokens(corpus: Corpus, letter_start: int, letter_end: int):
    """The inclusive span of `corpus.letters` as model tokens, one separator between words."""
    owners = corpus.letter_word[letter_start : letter_end + 1]
    letters = corpus.letters[letter_start : letter_end + 1]
    # A word changes where the owner changes; a basmala that opens a surah is kept as one unit.
    breaks = np.flatnonzero(owners[1:] != owners[:-1]) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(letters)]])
    tokens: list[int] = []
    token_word: list[int] = []
    word_first, word_last = [], []
    for w, (a, b) in enumerate(zip(starts, ends)):
        if w:
            tokens.append(WORD_SEP)
            token_word.append(-1)
        word_first.append(len(tokens))
        tokens.extend(_LETTER_ID[c] for c in letters[a:b])
        token_word.extend([w] * (b - a))
        word_last.append(len(tokens) - 1)
    return np.array(tokens), np.array(token_word), np.array(word_first), np.array(word_last), owners[starts]


def align(
    log_probs: np.ndarray, corpus: Corpus, letter_start: int, letter_end: int,
    *, back_words: int = BACK_WORDS, jump_cost: float = JUMP_COST, free_ends: bool = False,
    other_cost: float | None = None,
) -> Aligned | None:  # fmt: skip
    """Align the inclusive span of `corpus.letters` to the scores; edge words may be partial.

    See `viterbi` for `free_ends` and `other_cost`.
    """
    tokens, token_word_arr, word_first, word_last, word_owner = _tokens(corpus, letter_start, letter_end)
    if log_probs.shape[0] < 2 or tokens.shape[0] > log_probs.shape[0]:
        return None
    path, jumped, total = viterbi(
        log_probs, tokens, word_first, word_last,
        back_words=back_words, jump_cost=jump_cost, free_ends=free_ends, other_cost=other_cost,
    )  # fmt: skip

    on_letter = np.flatnonzero(path % 2 == 1)
    spoken = token_word_arr[path[on_letter] // 2]
    keep = spoken >= 0
    on_letter, spoken = on_letter[keep], spoken[keep]
    if on_letter.size == 0:
        return None
    token = path[on_letter] // 2
    letter_scores = log_probs[on_letter, tokens[token]]
    new = np.concatenate([[True], (spoken[1:] != spoken[:-1]) | jumped[on_letter[1:]]])
    begin = np.flatnonzero(new)
    finish = np.concatenate([begin[1:] - 1, [on_letter.size - 1]])
    second, penult, letter_frames = [], [], []
    for a, b in zip(begin, finish):
        changes = a + 1 + np.flatnonzero(token[a + 1 : b + 1] != token[a:b])  # where each later letter starts
        letter_frames.append(on_letter[np.concatenate([[a], changes])])
        second.append(on_letter[changes[0]] if changes.size else on_letter[a])
        penult.append(on_letter[changes[-1] - 1] if changes.size else on_letter[b])
    local = spoken[begin]
    whole = np.ones(local.shape[0], dtype=bool)
    n = word_owner.shape[0]
    if letter_start > 0 and corpus.letter_word[letter_start - 1] == word_owner[0] and word_owner[0] != FILLER:
        whole[local == 0] = False
    if letter_end + 1 < len(corpus.letters) and corpus.letter_word[letter_end + 1] == word_owner[-1] and word_owner[-1] != FILLER:
        whole[local == n - 1] = False
    return Aligned(
        words=word_owner[local],
        first=on_letter[begin],
        last=on_letter[finish],
        second=np.array(second),
        penult=np.array(penult),
        whole=whole,
        restart=jumped[on_letter[begin]],
        confidence=np.exp(np.add.reduceat(letter_scores, begin) / (finish - begin + 1)),
        letters=ragged(letter_frames),
        score=total / log_probs.shape[0],
    )
