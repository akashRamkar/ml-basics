"""
=====================================================================
   THE CLASSROOM OF WORDS
   What is ATTENTION? What is a TRANSFORMER?

   Written so that a 10-year-old can follow along.
   Only needs NumPy.   Run it with:
       uv run python src/ml/02_attention_transformer.py
=====================================================================

THE BIG IDEA (read this first!)
-------------------------------
Read this sentence:

        "The cat sat on the mat because it was tired."

Who is "it"? The cat or the mat? You knew straight away: the CAT,
because mats don't get tired. To work that out, your brain jumped
back and LOOKED AT the other words, and paid more attention to
"cat" than to "on" or "the".

That jump is ATTENTION:

    every word looks at every other word and asks
    "which of you matter to ME?"

then it borrows some meaning from the words that matter most.

In the last lesson (01_next_word_rnn.py), Teddy the RNN read one word at
a time and kept everything in one small memory notebook. Old words
slowly faded from the notebook. Attention has no fading notebook:
every word can look straight back at ANY other word, near or far.

A TRANSFORMER is a robot built out of attention, stacked up like
LEGO bricks. It is the brain inside ChatGPT, Claude and friends.

THE CLASSROOM STORY
-------------------
Pretend every word is a student in a classroom. Each student carries
three things:

    QUESTION  (Query)  "What am I looking for?"
    NAME TAG  (Key)    "Here is what I am."
    BACKPACK  (Value)  "Here is the stuff I can share."

A student compares their QUESTION with everyone's NAME TAG. The better
a name tag matches, the more attention that student gets. Then the
student takes a bit from each backpack: a big scoop from students who
matched well, a tiny scoop from the others.

That is the whole trick. Everything else is details.

HOW TO PLAY WITH IT
-------------------
Change the SETTINGS below, run the file, compare.

CONCEPTS IN THIS FILE (in the order you will meet them)
-------------------------------------------------------
 PART 1: attention BY HAND (we choose the numbers, so you can read them)
 Step 1   Word features      - describing words with numbers we understand
 Step 2   Query, Key, Value  - question, name tag, backpack
 Step 3   Dot product        - "how well does a question match a name tag?"
 Step 4   Scaling            - calming the scores down
 Step 5   Softmax            - turning scores into attention (percent)
 Step 6   Weighted mix       - filling up from the backpacks
 Step 7   Attention table    - every word looks at every word at once
 Step 8   Causal mask        - no peeking at the future!
 Step 9   Multi-head         - asking several questions at once
 Step 10  Positions          - attention can't tell order without them

 PART 2: a REAL tiny transformer that LEARNS its own questions
 Step 11  Embeddings         - the robot's own word numbers (learned)
 Step 12  Transformer block  - attention + feed-forward + shortcuts
 Step 13  Training           - guess, check, fix knobs, repeat
 Step 14  Peeking inside     - who does each word pay attention to?
 Step 15  Generation         - letting the robot write on its own
"""

import re

import numpy as np


# =====================================================================
# SETTINGS  -  the knobs YOU can turn. Change these, run, compare!
# =====================================================================
# --- Part 1: the hand-made example ---
STORY = "the cat sat on the mat because it was tired"
QUESTION_STRENGTH = 10.0   # how LOUDLY each word asks its question.
                           # Try 1.0 (mumbling) or 30.0 (shouting).

# --- Part 2: the sentences the real transformer learns from ---
# The word after "is" depends on WHO the sentence is about, so the
# robot has to look back to find out. Add your own sentences!
SENTENCES = [
    "the cat is sleeping .",
    "the teddy is reading .",
    "the dog is barking .",
    "the cat on the sofa is sleeping .",
    "the teddy on the sofa is reading .",
    "the dog in the library is barking .",
    "the teddy in the library is reading .",
    "the cat in the library is sleeping .",
]
# Sentences to peek inside after training (must use known words)
PEEK_TRAINED = ["the cat is", "the teddy on the sofa is"]
PEEK_NEW = ["the dog on the sofa is"]       # never seen in training!
GENERATE_FROM = ["the cat", "the dog in the", "the teddy on the sofa"]

# --- Part 2: the robot's brain ---
SEED = 59              # any whole number; same seed = same results
WORD_SIZE = 16         # how many numbers describe each word
THINK_SIZE = 32        # size of the "think about it" layer (feed-forward)
STARTING_KNOB_SIZE = 0.1

# --- Part 2: training ---
LEARNING_RATE = 0.2    # try 0.5: some seeds blow up (loss shoots to ~20)!
EPOCHS = 600
CLIP_LIMIT = 5.0
TRAINING_PRINTS = 6


# ---------------------------------------------------------------------
# Little helpers that make the printout pretty. Not part of the ML!
# ---------------------------------------------------------------------
def title(text):
    print("\n" + "=" * 68)
    print("  " + text)
    print("=" * 68)


def bar(fraction, width=30):
    """Draw a number between 0 and 1 as a bar of blocks, like a chart."""
    fraction = min(max(fraction, 0.0), 1.0)
    filled = int(round(fraction * width))
    return "#" * filled + "." * (width - filled)


SHADES = " .:-=+*#%@"   # light -> dark


def shade(fraction):
    """One character that is darker when the number is bigger."""
    fraction = min(max(fraction, 0.0), 1.0)
    return SHADES[int(round(fraction * (len(SHADES) - 1)))]


def heatmap(weights, row_words, col_words, width=6):
    """Print an attention table as a picture made of characters."""
    print("  " + " " * 10 + "looks at ->")
    print("  " + " " * 10 + "".join(f"{w[:width - 1]:>{width}}" for w in col_words))
    for word, row in zip(row_words, weights):
        cells = "".join(f"{shade(x) * 3:>{width}}" for x in row)
        print(f"  {word:>9} {cells}")
    print(f"  (darker = more attention.  scale: '{SHADES}')")


def rounded(numbers, places=2):
    return np.round(numbers, places) + 0.0     # + 0.0 removes ugly -0.0


def softmax(scores, axis=-1):
    """Turn any scores into chances that are all positive and add up to 1."""
    scores = scores - np.max(scores, axis=axis, keepdims=True)  # avoids overflow
    e = np.exp(scores)
    return e / np.sum(e, axis=axis, keepdims=True)


# #####################################################################
#
#   PART 1:  ATTENTION BY HAND
#
#   Real robots invent their own numbers, and those numbers are hard
#   for humans to read. So first WE pick the numbers, and each number
#   means something we can understand. Same maths as the real thing.
#
# #####################################################################


# =====================================================================
# STEP 1: WORD FEATURES  (describing words with numbers)
# ---------------------------------------------------------------------
# Computers only understand numbers. So we describe each word with a
# few "yes/no" boxes, like a trading card:
#
#     alive?   thing?   action?   describing?   pointer?   little?
#
# "cat" ticks "alive". "mat" ticks "thing". "it" is a POINTER word:
# it points at some other word, and we don't yet know which one.
# =====================================================================
FEATURES = ["alive", "thing", "action", "describe", "pointer", "little"]

WORD_CARDS = {
    #            alive thing action describe pointer little
    "cat":      [1,    0,    0,     0,       0,      0],
    "mat":      [0,    1,    0,     0,       0,      0],
    "sat":      [0,    0,    1,     0,       0,      0],
    "was":      [0,    0,    1,     0,       0,      0],
    "tired":    [0,    0,    0,     1,       0,      0],
    "it":       [0,    0,    0,     0,       1,      0],
    "the":      [0,    0,    0,     0,       0,      1],
    "on":       [0,    0,    0,     0,       0,      1],
    "because":  [0,    0,    0,     0,       0,      1],
}

story_words = STORY.split()
unknown = [w for w in story_words if w not in WORD_CARDS]
if unknown:
    raise SystemExit(f"STORY uses words without a trading card: {unknown}. "
                     "Add them to WORD_CARDS first!")
if "it" not in story_words:
    raise SystemExit("STORY needs the word 'it': Part 1 follows what 'it' looks at.")
X = np.array([WORD_CARDS[w] for w in story_words], dtype=float)
N_FEATURES = len(FEATURES)

title("STEP 1: WORD FEATURES - every word gets a trading card")
print(f"  Story: \"{STORY}\"\n")
print("  " + " " * 10 + "".join(f"{f:>9}" for f in FEATURES))
for word, card in zip(story_words, X):
    print(f"  {word:>9} " + "".join(f"{int(x):>9}" for x in card))


# =====================================================================
# STEP 2: QUERY, KEY, VALUE  (question, name tag, backpack)
# ---------------------------------------------------------------------
# Each word makes three new lists of numbers from its trading card:
#
#   KEY   (name tag) "this is what I am".   Here: just the card itself.
#   VALUE (backpack) "this is what I share". Here: also the card itself.
#   QUERY (question) "this is what I'm looking for". This one is made
#         by a QUESTION MAKER: a table of rules that turns
#         "what I am" into "what I want to find".
#
# Our hand-made rules:
#   * a POINTER word ("it") asks:  "who here is ALIVE?"
#       (we are pretending "it" already heard the clue "tired",
#        and only living things get tired)
#   * a DESCRIBING word ("tired") asks: "who here is ALIVE?"
#   * an ACTION word ("sat") asks:  "who is ALIVE?" (who did it?)
#   * an ALIVE word ("cat") asks:   "what ACTION happened?"
#   * a THING ("mat") asks:         "what ACTION happened?"
#   * little words ("the", "on") ask nothing at all (all zeros).
#
# In a real transformer these three makers are knob tables that the
# robot LEARNS by itself (we will see that in Part 2).
# =====================================================================
def question_maker(looks_for):
    """Build the question table from rules like {'pointer': ['alive']}."""
    table = np.zeros((N_FEATURES, N_FEATURES))
    for i_am, wants in looks_for.items():
        for want in wants:
            table[FEATURES.index(i_am), FEATURES.index(want)] = 1.0
    return table * QUESTION_STRENGTH


W_query = question_maker({
    "pointer": ["alive"],
    "describe": ["alive"],
    "action": ["alive"],
    "alive": ["action"],
    "thing": ["action"],
})
W_key = np.eye(N_FEATURES)      # name tag = my own card
W_value = np.eye(N_FEATURES)    # backpack = my own card

Q = X @ W_query     # one question per word
K = X @ W_key       # one name tag per word
V = X @ W_value     # one backpack per word

title("STEP 2: QUERY, KEY, VALUE - question, name tag, backpack")
it = story_words.index("it")
print("  Let's follow the word 'it'.\n")
print(f"  'it' QUESTION : {rounded(Q[it])}")
print("                  (a big number under 'alive' = \"who is alive?\")")
print(f"  'cat' NAME TAG: {rounded(K[story_words.index('cat')])}")
print(f"  'mat' NAME TAG: {rounded(K[story_words.index('mat')])}")
print(f"  boxes are: {FEATURES}")


# =====================================================================
# STEP 3: DOT PRODUCT  (does the question match the name tag?)
# ---------------------------------------------------------------------
# To see how well a question matches a name tag, we multiply the two
# lists box by box and add it all up. This is called a DOT PRODUCT.
#
#   question [0, 0, ...]  .  tag [1, 0, ...]   ->  0x1 + 0x0 + ...
#
# If both lists have big numbers in the SAME boxes, the total is big:
# a good match. If they never overlap, the total is 0: no match.
# =====================================================================
scores = Q[it] @ K.T      # 'it' compared with every name tag

title("STEP 3: DOT PRODUCT - 'it' compares its question with every name tag")
for word, s in zip(story_words, scores):
    print(f"  'it' vs {word!r:10} score = {s:6.2f}")


# =====================================================================
# STEP 4: SCALING  (calming the scores down)
# ---------------------------------------------------------------------
# When lists are long, dot products can get HUGE, and huge scores make
# the robot so sure of itself that it stops learning. So we divide
# every score by the square root of the list length.
#
#     scaled score = score / sqrt(how many boxes)
# =====================================================================
scale = np.sqrt(N_FEATURES)
scaled = scores / scale

title("STEP 4: SCALING - divide by sqrt(boxes) to calm things down")
print(f"  {N_FEATURES} boxes, so we divide by sqrt({N_FEATURES}) = {scale:.2f}")
print(f"  scaled scores: {rounded(scaled)}")


# =====================================================================
# STEP 5: SOFTMAX  (scores -> attention in percent)
# ---------------------------------------------------------------------
# Softmax turns any scores into percentages that add up to 100%.
# A big score gets a big slice of the pie. These slices are called the
# ATTENTION WEIGHTS: how much 'it' listens to each word.
# =====================================================================
attention = softmax(scaled)

title("STEP 5: SOFTMAX - how much does 'it' listen to each word?")
for word, a in zip(story_words, attention):
    print(f"  {word:>9} {a:6.1%}  {bar(a)}")
print(f"  total = {attention.sum():.0%}")
print("\n  'it' pays most attention to 'cat'. It figured out who 'it' is!")


# =====================================================================
# STEP 6: WEIGHTED MIX  (filling up from the backpacks)
# ---------------------------------------------------------------------
# Now 'it' takes stuff from every backpack, using its attention as the
# size of each scoop:
#
#   new 'it' = 87% x cat's backpack + 2% x the's backpack + ...
#
# Before, 'it' was just "some pointer word". After, 'it' carries the
# meaning "alive", borrowed from the cat. Its meaning got UPGRADED
# by looking at the words around it.
# =====================================================================
new_it = attention @ V

title("STEP 6: WEIGHTED MIX - 'it' fills up from the backpacks")
print("  " + " " * 12 + "".join(f"{f:>9}" for f in FEATURES))
print("  'it' before " + "".join(f"{x:9.2f}" for x in X[it]))
print("  'it' after  " + "".join(f"{x:9.2f}" for x in new_it))
print("\n  'it' now has a big 'alive' number: it has soaked up 'cat'.")


# =====================================================================
# STEP 7: THE ATTENTION TABLE  (everyone looks at everyone at once)
# ---------------------------------------------------------------------
# We did 'it' alone, but EVERY word does the same thing, all at the
# same time. Stack all the questions and all the name tags, and ONE
# multiplication gives every score at once:
#
#   attention = softmax( Q x K-transposed / sqrt(boxes) )
#   output    = attention x V
#
# That one line is the famous formula from the 2017 paper
# "Attention Is All You Need", which invented the transformer.
# Doing every word at once is also why transformers are fast on
# graphics cards, while an RNN must read one word after another.
# =====================================================================
def attend(Q, K, V, mask=None):
    scores = Q @ K.T / np.sqrt(K.shape[1])
    if mask is not None:
        scores = np.where(mask, scores, -1e9)   # "you may not look here"
    weights = softmax(scores)
    return weights @ V, weights


_, full_table = attend(Q, K, V)

title("STEP 7: ATTENTION TABLE - every word looks at every word")
heatmap(full_table, story_words, story_words)
print("\n  Read across a row: that word's attention.")
print("  'sat' and 'tired' also found the cat. 'cat' and 'mat' found the")
print("  actions. Little words asked nothing, so they spread out evenly.")


# =====================================================================
# STEP 8: CAUSAL MASK  (no peeking at the future!)
# ---------------------------------------------------------------------
# If the robot's job is to GUESS THE NEXT WORD, it must not look at
# words that come later: that would be cheating, like reading the
# answers at the back of the book.
#
# So we cover up the future with a MASK. Each word may only look at
# itself and the words BEFORE it. The table becomes a triangle.
# GPT-style robots (the ones that write) always use this mask.
# =====================================================================
n = len(story_words)
causal_mask = np.tril(np.ones((n, n), dtype=bool))   # lower triangle
_, masked_table = attend(Q, K, V, causal_mask)

title("STEP 8: CAUSAL MASK - words may only look backwards")
heatmap(masked_table, story_words, story_words)
print("\n  Everything above the diagonal is blank: the future is hidden.")
print("  'it' can still find 'cat', because 'cat' came earlier.")


# =====================================================================
# STEP 9: MULTI-HEAD ATTENTION  (asking several questions at once)
# ---------------------------------------------------------------------
# One question is not enough. When you read "it", you might wonder
# BOTH "who is it?" AND "what happened to it?".
#
# So a transformer has several HEADS. Each head has its own question
# maker and asks its own question. Then the answers are glued
# together. Like a team of detectives, each hunting a different clue.
#
# Head 1 = the "WHO?" head (the one we built above)
# Head 2 = the "WHAT HAPPENED?" head:
#          pointers and alive things look for ACTIONS and DESCRIPTIONS
# =====================================================================
W_query_2 = question_maker({
    "pointer": ["action", "describe"],
    "alive": ["action", "describe"],
})
_, head_1 = attend(X @ W_query, K, V)
_, head_2 = attend(X @ W_query_2, K, V)

title("STEP 9: MULTI-HEAD - two detectives look at the same sentence")
print("  What does 'it' look at?\n")
print(f"  {'':>9} {'head 1: WHO?':>14} {'head 2: WHAT HAPPENED?':>24}")
for j, word in enumerate(story_words):
    print(f"  {word:>9} {head_1[it, j]:>14.0%} {head_2[it, j]:>24.0%}")
print("\n  Head 1 found the cat. Head 2 found 'sat', 'was' and 'tired'.")
print("  Together, 'it' learns: a living thing, that sat and was tired.")


# =====================================================================
# STEP 10: POSITIONS  (attention can't tell the order of words!)
# ---------------------------------------------------------------------
# Here's a surprise. Attention only compares name tags. It never
# checks WHERE a word is. So to plain attention these two sentences
# look exactly the same:
#
#      "dog bites man"     and     "man bites dog"
#
# Very different news for the man!
#
# The fix: give every word a POSITION STICKER ("I'm word #1", "I'm
# word #2", ...) and add it onto the word's card. Now the same word
# in a different place has slightly different numbers.
#
# Here 'bites' asks: "who is getting bitten?" (the word AFTER me).
# Small cards just for this step:  [dog?, man?, action?]
# Stickers add three more boxes:   [am I #1?, am I #2?, am I #3?]
# =====================================================================
BITE_CARDS = {"dog": [1, 0, 0], "man": [0, 1, 0], "bites": [0, 0, 1]}


def who_gets_bitten(sentence, use_stickers):
    words = sentence.split()
    cards = np.array([BITE_CARDS[w] for w in words], dtype=float)
    if use_stickers:
        cards = np.hstack([cards, np.eye(len(words))])   # add the stickers
    question = np.zeros(cards.shape[1])
    if use_stickers:
        # "who is sitting in seat #3, right after me?"
        question[3 + 2] = QUESTION_STRENGTH
    else:
        # Without stickers, the best 'bites' can ask is "who is a dog or
        # a man?" There is no box that says WHERE a word is.
        question[[0, 1]] = QUESTION_STRENGTH
    weights = softmax(question @ cards.T / np.sqrt(cards.shape[1]))
    return {w: weights[i] for i, w in enumerate(words) if w != "bites"}


title("STEP 10: POSITIONS - order matters, but attention is blind to it")
for use_stickers in (False, True):
    print("  WITH position stickers:" if use_stickers
          else "  WITHOUT position stickers:")
    for sentence in ("dog bites man", "man bites dog"):
        att = who_gets_bitten(sentence, use_stickers)
        print(f"    {sentence!r:16} who gets bitten?  "
              f"dog {att['dog']:4.0%}  man {att['man']:4.0%}")
    print()
print("  Without stickers 'bites' gives the SAME answer for both sentences:")
print("  it can't tell who comes first. With stickers it gets it right.")
print("\n  (Real transformers use stickers made of sine waves, or LEARN")
print("   them. Our Part 2 robot learns its own stickers.)")


# #####################################################################
#
#   PART 2:  A REAL (TINY) TRANSFORMER THAT LEARNS
#
#   In Part 1 WE wrote the question rules. Now the robot starts with
#   random knobs and must DISCOVER good questions, name tags and
#   backpacks on its own, just by trying to guess the next word.
#
#   THE PUZZLE we give it: in every sentence, the word after "is"
#   depends on WHO the sentence is about:
#
#       cat -> sleeping      teddy -> reading      dog -> barking
#
#   and that word can be right next to "is", or far back. The word
#   "is" by itself has no idea what comes next. To get it right, "is"
#   must LOOK BACK and find the cat, teddy or dog. That is attention.
#
# #####################################################################
dice = np.random.default_rng(SEED)


def tokenize(text):
    return re.findall(r"[a-z']+|[.,!?;:]", text.lower())


def to_ids(text):
    """Text -> word numbers. Complains nicely instead of crashing."""
    words = tokenize(text)
    unknown = [w for w in words if w not in word_to_number]
    if unknown:
        raise SystemExit(f"{text!r} uses words the robot never learned: {unknown}")
    if len(words) > MAX_LENGTH:
        raise SystemExit(f"{text!r} is longer than the robot's {MAX_LENGTH} "
                         "position stickers (its context window).")
    return np.array([word_to_number[w] for w in words])


sentences = [tokenize(s) for s in SENTENCES]
vocab = list(dict.fromkeys(w for s in sentences for w in s))
word_to_number = {w: i for i, w in enumerate(vocab)}
VOCAB_SIZE = len(vocab)
MAX_LENGTH = max(len(s) for s in sentences)   # how many position stickers
# For every sentence: read word i, guess word i+1
lessons = [(np.array([word_to_number[w] for w in s[:-1]]),
            np.array([word_to_number[w] for w in s[1:]])) for s in sentences]


# =====================================================================
# STEP 11: EMBEDDINGS  (the robot's own trading cards)
# ---------------------------------------------------------------------
# In Part 1 we wrote every word's trading card by hand. Now each word
# gets a card of WORD_SIZE random numbers, and the robot will tune
# them while it learns. These learned cards are called EMBEDDINGS.
#
# Each position also gets a learned sticker (position embedding),
# and we add the two together:
#
#     what the robot sees = word card + position sticker
# =====================================================================
def knobs(*shape):
    return dice.normal(0, STARTING_KNOB_SIZE, shape)


params = {
    "word_cards": knobs(VOCAB_SIZE, WORD_SIZE),
    "stickers":   knobs(MAX_LENGTH, WORD_SIZE),
    # attention: question maker, name-tag maker, backpack maker, mixer
    "W_q": knobs(WORD_SIZE, WORD_SIZE),
    "W_k": knobs(WORD_SIZE, WORD_SIZE),
    "W_v": knobs(WORD_SIZE, WORD_SIZE),
    "W_o": knobs(WORD_SIZE, WORD_SIZE),
    # feed-forward "think about it" layer
    "W_1": knobs(WORD_SIZE, THINK_SIZE), "b_1": np.zeros(THINK_SIZE),
    "W_2": knobs(THINK_SIZE, WORD_SIZE), "b_2": np.zeros(WORD_SIZE),
    # final guess: turn a word's numbers into a score for every word
    "W_out": knobs(WORD_SIZE, VOCAB_SIZE), "b_out": np.zeros(VOCAB_SIZE),
}

title("STEP 11: EMBEDDINGS - random trading cards the robot will tune")
print("  The robot learns from these sentences:")
for s in SENTENCES:
    print(f"    {s}")
print(f"\n  {VOCAB_SIZE} different words. Longest sentence: {MAX_LENGTH} tokens.")
print(f"  Each word card has {WORD_SIZE} numbers. 'cat' starts as:")
print(f"    {rounded(params['word_cards'][word_to_number['cat']][:8])} ...")
print(f"  Total knobs in the robot: {sum(p.size for p in params.values())}")


# =====================================================================
# STEP 12: THE TRANSFORMER BLOCK
# ---------------------------------------------------------------------
# A transformer block is two rooms, one after the other:
#
#   word cards + position stickers
#            |
#            v
#   +-------------------------+
#   | ATTENTION ROOM          |   words look at each other and
#   | (with causal mask)      |   borrow meaning (Steps 2-8)
#   +-------------------------+
#            |  + shortcut (add the input back on)
#            v
#   +-------------------------+
#   | THINKING ROOM           |   each word thinks ALONE about what
#   | (feed-forward)          |   it just learned. No looking around.
#   +-------------------------+
#            |  + shortcut
#            v
#   guess the next word (softmax over the vocabulary)
#
# SHORTCUTS (called "residual connections"): each room ADDS its result
# onto what came in, instead of replacing it. So nothing gets lost,
# and learning is much easier.
#
# Big robots stack this block dozens of times and use many heads.
# Ours has ONE block and ONE head. (Big robots also have a "layer
# norm" that keeps numbers tidy. We skip it to keep the maths short.)
# =====================================================================
def forward(word_ids, p):
    """Read the words, return guesses plus everything we need for learning."""
    n = len(word_ids)
    x = p["word_cards"][word_ids] + p["stickers"][:n]

    # --- attention room (Steps 2-8, with learned knobs) ---
    q, k, v = x @ p["W_q"], x @ p["W_k"], x @ p["W_v"]
    mask = np.tril(np.ones((n, n), dtype=bool))
    att_out, weights = attend(q, k, v, mask)
    r1 = x + att_out @ p["W_o"]                           # shortcut

    # --- thinking room ---
    h_before = r1 @ p["W_1"] + p["b_1"]
    h = np.maximum(h_before, 0)                           # ReLU: negatives -> 0
    r2 = r1 + h @ p["W_2"] + p["b_2"]                     # shortcut

    # --- guess ---
    chances = softmax(r2 @ p["W_out"] + p["b_out"])
    memo = dict(x=x, q=q, k=k, v=v, weights=weights, att_out=att_out,
                r1=r1, h_before=h_before, h=h, r2=r2)
    return chances, memo


title("STEP 12: TRANSFORMER BLOCK - attention room + thinking room")
print("  cards + stickers -> [ATTENTION ROOM] -> + shortcut")
print("                   -> [THINKING ROOM]  -> + shortcut -> guess")
print("  (1 block, 1 head. Big robots: dozens of blocks and heads.)")


# =====================================================================
# STEP 13: TRAINING  (guess -> check -> fix knobs -> repeat)
# ---------------------------------------------------------------------
# Exactly like Teddy the RNN:
#   1. guess the next word at every position (all at once!)
#   2. LOSS: how surprised were we by the right answer?
#   3. BACKPROPAGATION: walk backwards through the rooms and work out
#      how much each knob is to blame
#   4. GRADIENT DESCENT: turn every knob a tiny bit downhill
#
# The backward pass below is just the chain rule, room by room,
# in the opposite order to forward(). You don't need to follow every
# line: the idea is "blame flows backwards".
# =====================================================================
def backward(word_ids, answers, chances, memo, p):
    n = len(word_ids)
    g = {}

    # guess -> blame on the scores
    d_scores = chances.copy()
    d_scores[np.arange(n), answers] -= 1
    d_scores /= n
    g["W_out"] = memo["r2"].T @ d_scores
    g["b_out"] = d_scores.sum(0)
    d_r2 = d_scores @ p["W_out"].T

    # thinking room (plus its shortcut)
    g["W_2"] = memo["h"].T @ d_r2
    g["b_2"] = d_r2.sum(0)
    d_h = (d_r2 @ p["W_2"].T) * (memo["h_before"] > 0)
    g["W_1"] = memo["r1"].T @ d_h
    g["b_1"] = d_h.sum(0)
    d_r1 = d_r2 + d_h @ p["W_1"].T

    # attention room (plus its shortcut)
    g["W_o"] = memo["att_out"].T @ d_r1
    d_att = d_r1 @ p["W_o"].T
    w = memo["weights"]
    d_w = d_att @ memo["v"].T
    d_v = w.T @ d_att
    d_s = w * (d_w - (d_w * w).sum(1, keepdims=True)) / np.sqrt(WORD_SIZE)
    d_q = d_s @ memo["k"]
    d_k = d_s.T @ memo["q"]
    x = memo["x"]
    g["W_q"], g["W_k"], g["W_v"] = x.T @ d_q, x.T @ d_k, x.T @ d_v
    d_x = d_r1 + d_q @ p["W_q"].T + d_k @ p["W_k"].T + d_v @ p["W_v"].T

    # back into the word cards and position stickers
    g["word_cards"] = np.zeros_like(p["word_cards"])
    np.add.at(g["word_cards"], word_ids, d_x)
    g["stickers"] = np.zeros_like(p["stickers"])
    g["stickers"][:n] = d_x
    return g


def loss_of(chances, answers):
    return -np.mean(np.log(chances[np.arange(len(answers)), answers] + 1e-12))


def after_is_score():
    """Of the sentences with 'is' in them, how many does it get right after 'is'?"""
    right = tested = 0
    is_number = word_to_number.get("is")
    for word_ids, answers in lessons:
        if is_number not in word_ids:
            continue                          # no 'is' in this sentence
        chances, _ = forward(word_ids, params)
        pos = list(word_ids).index(is_number)
        right += chances[pos].argmax() == answers[pos]
        tested += 1
    return right / max(tested, 1)


title("STEP 13: TRAINING - guess, check, fix knobs, repeat")
print_every = max(1, EPOCHS // TRAINING_PRINTS)
for epoch in range(1, EPOCHS + 1):
    total_loss = 0.0
    for word_ids, answers in lessons:              # one sentence at a time
        chances, memo = forward(word_ids, params)
        total_loss += loss_of(chances, answers)
        grads = backward(word_ids, answers, chances, memo, params)
        for name in params:
            np.clip(grads[name], -CLIP_LIMIT, CLIP_LIMIT, out=grads[name])
            params[name] -= LEARNING_RATE * grads[name]
    if epoch in (1, EPOCHS) or epoch % print_every == 0:
        right = after_is_score()
        print(f"  epoch {epoch:4}   loss = {total_loss / len(lessons):.4f}   "
              f"right after 'is' = {right:5.0%}  {bar(right, 20)}")
print("\n  Why doesn't the loss reach 0? Some next words are a coin toss:")
print("  the first 'the' can be followed by cat, teddy or dog, and the")
print("  animal by 'is', 'on' or 'in'. NOBODY can know which, so the robot")
print("  is always a bit surprised there. That's fair! What matters is")
print("  the word after 'is', which CAN be worked out by looking back.")


# =====================================================================
# STEP 14: PEEKING INSIDE  (who does "is" pay attention to?)
# ---------------------------------------------------------------------
# Now the fun part. Nobody told the robot what to look at. Let's see
# what question it invented for itself.
#
# An RNN would have to HOPE its memory notebook still remembers "cat"
# after "on the sofa". A transformer just LOOKS back at it.
#
# We also test it on sentences it has NEVER seen, like "the dog on the
# sofa is". If it really learned "look back for the animal", it should
# still get these right. (A tiny robot with tiny data might not!)
# =====================================================================
def peek(sentence):
    words = tokenize(sentence)
    chances, memo = forward(to_ids(sentence), params)
    look = memo["weights"][-1]              # the last word's attention
    guess = vocab[chances[-1].argmax()]
    print(f"\n  \"{sentence}\"  ->  guesses {guess!r} "
          f"({chances[-1].max():.0%} sure)")
    for word, a in zip(words, look):
        print(f"    {word:>9} {a:5.0%}  {bar(a, 25)}")


title("STEP 14: PEEKING INSIDE - where does 'is' look?")
print("  Sentences it practised on:")
for s in PEEK_TRAINED:
    peek(s)
print("\n  ---------------------------------------------------------")
print("  Sentences it has NEVER seen:")
for s in PEEK_NEW:
    peek(s)

# The full table for one sentence (plus the robot's guess), like Step 8
example = PEEK_TRAINED[-1]
chances, _ = forward(to_ids(example), params)
example = f"{example} {vocab[chances[-1].argmax()]}"
if len(tokenize(example)) > MAX_LENGTH:
    example = PEEK_TRAINED[-1]               # no room for the guess
_, memo = forward(to_ids(example), params)
example = tokenize(example)
print(f"\n  Every word's attention in \"{' '.join(example)}\":")
heatmap(memo["weights"], example, example)
print("\n  Look along the 'is' row: the darkest box should be the animal.")
print("  Other rows may look strange: the robot only learns the clues it")
print("  NEEDS. Try a different SEED and see if it finds other clues!")


# =====================================================================
# STEP 15: GENERATION  (letting the robot write on its own)
# ---------------------------------------------------------------------
# Give it the start of a sentence. It guesses the next word, adds it,
# then reads the WHOLE sentence again (with attention) to guess the
# one after that. Over and over, until it writes a full stop.
#
# Our robot only has MAX_LENGTH position stickers, so it can't write
# longer than that. Big robots have thousands of stickers. That limit
# is what people call the "context window".
# =====================================================================
title("STEP 15: GENERATION - the robot finishes sentences by itself")
for start in GENERATE_FROM:
    written = list(to_ids(start))
    while len(written) < MAX_LENGTH:
        chances, _ = forward(np.array(written), params)
        next_word = chances[-1].argmax()          # pick its favourite guess
        written.append(next_word)
        if vocab[next_word] in {".", "!", "?"}:
            break
    print(f"  {start!r:24} -> " + " ".join(vocab[i] for i in written))


# =====================================================================
# WHAT DID WE LEARN?
# =====================================================================
title("RECAP")
print("""  * ATTENTION: each word asks a QUESTION, compares it with every
    word's NAME TAG, and fills up from their BACKPACKS. Better match
    = bigger scoop.
  * The formula:  softmax(Q x K-transposed / sqrt(size)) x V
  * CAUSAL MASK: no peeking at future words when guessing.
  * MULTI-HEAD: several questions at once, like a team of detectives.
  * POSITIONS: attention is blind to order, so we add stickers.
  * TRANSFORMER BLOCK: attention room + thinking room, with shortcuts.
    Stack many blocks and you get the brains behind modern chatbots.

  Things to try:
    - QUESTION_STRENGTH = 1.0   -> attention becomes blurry and unsure
    - STORY = "the cat was tired because it sat on the mat"
    - WORD_SIZE = 4             -> a tiny brain: does it still learn?
    - EPOCHS = 20               -> stop early: look at Step 14 again
    - A different SEED          -> does the robot invent other clues?
    - LEARNING_RATE = 0.5, SEED = 1 -> steps too big: it falls off the hill""")
