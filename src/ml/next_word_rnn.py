"""
=====================================================================
   TEDDY THE WORD-GUESSING ROBOT
   A tiny neural network (an RNN) that learns to guess the next word
   of a sentence.

   Written so that a 10-year-old can follow along.
   Only needs NumPy.   Run it with:
       uv run python src/ml/next_word_rnn.py
=====================================================================

THE BIG IDEA (read this first!)
-------------------------------
Imagine a robot that has never read a single word. We show it our
sentence again and again. Each time it tries to guess the next word.
When it guesses wrong, we tell it "you were THIS wrong", and it turns
some tiny knobs inside its brain a little bit. After many tries, the
knobs are set just right and it guesses every word correctly.

That is ALL machine learning is:
    guess  ->  check how wrong  ->  fix knobs a tiny bit  ->  repeat

HOW TO PLAY WITH IT
-------------------
Every setting you might want to change lives in the SETTINGS block
right below. Change one thing, run the file, compare. Nothing else in
the file needs editing: all the printouts adapt to your settings.

CONCEPTS IN THIS FILE (in the order you will meet them)
-------------------------------------------------------
 Step 1   Random seed        - making "random" repeatable
 Step 2   Tokenization       - cutting a sentence into word pieces
 Step 3   Vocabulary         - the list of every word the robot knows
 Step 4   One-hot encoding   - turning a word into numbers
 Step 5   Neuron, weights,   - the robot's tiny calculators and knobs
          bias
 Step 6   Activation (tanh)  - a squeeze ball that keeps numbers small
 Step 7   Hidden state       - the robot's memory notebook
 Step 8   Softmax            - turning scores into chances (percent)
 Step 9   Temperature        - making the robot bold or adventurous
 Step 10  Forward pass       - the robot reading and guessing
 Step 11  Loss               - a "how wrong was I?" score
 Step 12  Backpropagation    - working out which knob caused the mistake
 Step 13  Gradient descent   - walking downhill to fewer mistakes
          + learning rate    - how big each step is
          + epochs           - how many times we read the sentence
          + gradient clipping- a seat belt so steps are never too big
 Step 14  Inference          - using the trained robot
 Step 15  Generation         - letting the robot write on its own
          (greedy vs dice)
 Step 16  Overfitting        - memorising instead of understanding
"""

import re

import numpy as np


# =====================================================================
# SETTINGS  -  the knobs YOU can turn. Change these, run, compare!
# =====================================================================
# --- The data ---
SENTENCE = ("A cute soft teddy bear is reading a fiction book in the "
            "library while a cat is sleeping on the sofa.")

# --- The robot's brain ---
SEED = 59              # any whole number; same seed = same results
MEMORY_SIZE = 16       # how many numbers fit in the memory notebook
STARTING_KNOB_SIZE = 0.1   # how big the random starting knobs are

# --- Training ---
LEARNING_RATE = 1.0    # how big each downhill step is
EPOCHS = 300           # how many times the robot reads the sentence
CLIP_LIMIT = 5.0       # seat belt: no single gradient can be bigger
TRAINING_PRINTS = 6    # how many progress lines to print while training

# --- Writing on its own (generation) ---
START_WORD = None      # first word for generation; None = the sentence's first word
DICE_TEMPERATURES = [1.0, 5.0]   # temperatures to try when rolling dice
MAX_WORDS = None       # stop after this many words; None = twice the sentence length

# --- Printout ---
TOP_GUESSES_TO_SHOW = 5    # how many guesses to show in "a peek inside"
PEEK_WORDS = 4             # how many words the robot reads before the peek
NOTEBOOK_NUMBERS_TO_SHOW = 6

END_OF_SENTENCE = {".", "!", "?"}   # tokens that end a sentence


# ---------------------------------------------------------------------
# Little helpers that make the printout pretty. Not part of the ML!
# ---------------------------------------------------------------------
def title(text):
    print("\n" + "=" * 64)
    print("  " + text)
    print("=" * 64)


def bar(fraction, width=30):
    """Draw a number between 0 and 1 as a bar of blocks, like a chart."""
    fraction = min(max(fraction, 0.0), 1.0)
    filled = int(round(fraction * width))
    return "#" * filled + "." * (width - filled)


def short(numbers, how_many=NOTEBOOK_NUMBERS_TO_SHOW):
    """The first few numbers of a list, rounded (and without ugly -0.0)."""
    return np.round(numbers[:how_many], 2) + 0.0


# =====================================================================
# STEP 1: RANDOM SEED
# ---------------------------------------------------------------------
# The robot's knobs start in random positions (like shaking a box of
# dice). A "seed" makes the dice land the same way every time we run
# the program, so you always see the same results as your friend.
# Change SEED in the settings and the start will be different.
# =====================================================================
dice = np.random.default_rng(SEED)

title("STEP 1: RANDOM SEED - same dice rolls every time")
print(f"  Seed = {SEED}, so every run of this file gives the same results.")


# =====================================================================
# STEP 2: TOKENIZATION  (cutting the sentence into pieces)
# ---------------------------------------------------------------------
# A computer sees a sentence as one long string of letters. We cut it
# into pieces called TOKENS, like snapping a LEGO model into bricks.
# Here every word is a token, and punctuation like "." is a token too,
# so the robot can learn when a sentence ENDS.
# =====================================================================
def tokenize(text):
    # words (letters and apostrophes)  OR  a single punctuation mark
    return re.findall(r"[a-z']+|[.,!?;:]", text.lower())


tokens = tokenize(SENTENCE)

title("STEP 2: TOKENIZATION - cut the sentence into word bricks")
print(f"  Sentence : {SENTENCE}")
print(f"  Tokens   : {tokens}")
print(f"  That is {len(tokens)} tokens.")


# =====================================================================
# STEP 3: VOCABULARY  (the robot's dictionary)
# ---------------------------------------------------------------------
# The vocabulary is the list of every DIFFERENT word the robot knows.
# Each word gets a number, like seat numbers in a classroom.
# The robot can ONLY ever say words that are in this list.
# =====================================================================
vocab = list(dict.fromkeys(tokens))          # unique words, same order
word_to_number = {word: i for i, word in enumerate(vocab)}
number_to_word = {i: word for i, word in enumerate(vocab)}
VOCAB_SIZE = len(vocab)

title("STEP 3: VOCABULARY - every word gets a seat number")
for word, number in word_to_number.items():
    print(f"  seat {number:2}  ->  {word!r}")
print(f"  The robot knows {VOCAB_SIZE} different words.")


# =====================================================================
# STEP 4: ONE-HOT ENCODING  (turning a word into numbers)
# ---------------------------------------------------------------------
# Computers only understand numbers, not words.
# Picture a row of light switches, one for each word in the
# vocabulary. To show a word, we switch ON only that word's light and
# keep every other light OFF.
#
#     'cute'  ->  [0 1 0 0 0 ...]     (light number 1 is on)
#
# It is called "one-hot" because exactly ONE light is "hot" (on).
# Note: this is just a name tag. It does not tell the robot that
# "teddy" and "bear" go together. The robot has to LEARN that.
# =====================================================================
def one_hot(word):
    lights = np.zeros(VOCAB_SIZE)          # all lights OFF
    lights[word_to_number[word]] = 1.0     # switch ON this word's light
    return lights


title("STEP 4: ONE-HOT ENCODING - a row of light switches")
for word in vocab[:4]:
    print(f"  {word!r:10} -> {one_hot(word).astype(int)}")


# =====================================================================
# STEP 5: NEURONS, WEIGHTS and BIAS  (the robot's brain)
# ---------------------------------------------------------------------
# A NEURON is a tiny calculator. It takes some numbers in, multiplies
# each one by a KNOB setting, adds them all up, and adds a little
# extra nudge.
#
#     neuron output = (input1 x knob1) + (input2 x knob2) + ... + nudge
#
#   * The knobs are called WEIGHTS. A big weight means "this input is
#     really important". A weight near zero means "ignore this input".
#   * The nudge is called the BIAS. It is the neuron's starting mood.
#
# Lots of neurons side by side make a LAYER. We store all the knobs of
# a layer in a grid of numbers called a MATRIX, and "@" multiplies a
# whole layer in one go.
#
# LEARNING = finding good positions for all these knobs.
# At the start they are random, so the robot only guesses.
#
# Our robot's brain has three sets of knobs, plus two sets of nudges.
# We keep them all together in one dictionary called `brain`:
#   W_word      : looks at the CURRENT word          (input  -> memory)
#   W_memory    : looks at what it REMEMBERS so far  (memory -> memory)
#   W_guess     : turns memory into a guess          (memory -> scores)
#   bias_memory : nudges for the memory neurons
#   bias_guess  : nudges for the guess neurons
# =====================================================================
def random_knobs(rows, cols):
    return dice.standard_normal((rows, cols)) * STARTING_KNOB_SIZE


brain = {
    "W_word":      random_knobs(MEMORY_SIZE, VOCAB_SIZE),
    "W_memory":    random_knobs(MEMORY_SIZE, MEMORY_SIZE),
    "W_guess":     random_knobs(VOCAB_SIZE, MEMORY_SIZE),
    "bias_memory": np.zeros(MEMORY_SIZE),
    "bias_guess":  np.zeros(VOCAB_SIZE),
}

title("STEP 5: NEURONS, WEIGHTS & BIAS - the robot's knobs")
for name, knobs in brain.items():
    print(f"  {name:12} shape {str(knobs.shape):10} -> {knobs.size:4} knobs")
total_knobs = sum(knobs.size for knobs in brain.values())
print(f"  The robot's brain has {total_knobs} knobs, all set randomly.")
print("  (Big AI models like ChatGPT have BILLIONS of these knobs!)")


# =====================================================================
# STEP 6: ACTIVATION FUNCTION - tanh  (the squeeze ball)
# ---------------------------------------------------------------------
# After a neuron adds everything up, the answer could be huge, like
# 5000, or tiny, like -9000. tanh squeezes ANY number so it ends up
# between -1 and +1, like squeezing a stress ball: big pushes still
# only squash it so far.
#
#     tanh(0) = 0      tanh(1) = 0.76      tanh(100) = 1.0 (almost)
#
# This "bendiness" matters. Without it, stacking many layers would be
# no smarter than a single layer. It lets the robot learn curvy,
# complicated patterns, not just straight lines.
# =====================================================================
title("STEP 6: ACTIVATION (tanh) - squeeze any number into -1 ... +1")
for x in [-100, -2, -1, 0, 1, 2, 100]:
    print(f"  tanh({x:5}) = {np.tanh(x):+.2f}")


# =====================================================================
# STEP 7: HIDDEN STATE  (the robot's memory notebook)
# ---------------------------------------------------------------------
# When YOU read "A cute soft teddy ...", you remember the earlier words
# while reading the new one. The robot needs that too!
#
# The HIDDEN STATE is a notebook of MEMORY_SIZE numbers. After every
# word, the robot rewrites its notebook by mixing:
#     (a) the NEW word it just read, and
#     (b) what was ALREADY written in the notebook.
#
#  new_notebook = tanh( W_word @ new_word  +  W_memory @ old_notebook  +  bias )
#
# It is called "hidden" because we never tell the robot what to write.
# It invents its own secret code. A network that passes its notebook
# from word to word is called a RECURRENT Neural Network (RNN):
# "recurrent" means "comes back again".
# =====================================================================
def blank_notebook():
    return np.zeros(MEMORY_SIZE)


def update_memory(brain, word, old_notebook):
    return np.tanh(brain["W_word"] @ one_hot(word)
                   + brain["W_memory"] @ old_notebook
                   + brain["bias_memory"])


title("STEP 7: HIDDEN STATE - the robot's memory notebook")
first_word = tokens[0]
print(f"  blank notebook          : {short(blank_notebook())} "
      f"... ({MEMORY_SIZE} numbers)")
print(f"  after reading {first_word!r:9} : "
      f"{short(update_memory(brain, first_word, blank_notebook()))} ...")
print("  (Random knobs for now, so these notes don't mean anything yet.)")


# =====================================================================
# STEP 8: SOFTMAX  (turning scores into chances)
# ---------------------------------------------------------------------
# From its notebook, the robot gives every word in the vocabulary a
# SCORE. Scores can be any number, even negative, so they are hard to
# read. Softmax turns them into CHANCES that are all positive and add
# up to exactly 100%.
#
# Think of sharing 100 sweets among the words: a higher score gets a
# MUCH bigger share, but every word gets at least a crumb.
#
# How it works:
#   1. e ** score  -> makes every score positive (and big ones bigger)
#   2. divide by the total -> now everything adds up to 1 (= 100%)
# =====================================================================
def softmax(scores, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be bigger than 0 "
                         "(for 'always pick the favourite', use greedy mode)")
    scores = scores / temperature          # see STEP 9
    scores = scores - np.max(scores)       # safety trick: avoids huge numbers,
                                           # does not change the answer
    positive = np.exp(scores)
    return positive / positive.sum()


def guess_chances(brain, notebook, temperature=1.0):
    """Turn the notebook into a chance for every word in the vocabulary."""
    scores = brain["W_guess"] @ notebook + brain["bias_guess"]
    return softmax(scores, temperature)


title("STEP 8: SOFTMAX - share 100% among the words")
demo_words = ["bear", "cat", "car"]
demo_scores = np.array([2.0, 1.0, 0.1])
demo_chances = softmax(demo_scores)
for w, s, p in zip(demo_words, demo_scores, demo_chances):
    print(f"  {w:5} score {s:4.1f} -> {p*100:5.1f}%  {bar(p)}")
print(f"  Total = {demo_chances.sum()*100:.0f}%")


# =====================================================================
# STEP 9: TEMPERATURE  (bold or adventurous?)
# ---------------------------------------------------------------------
# Before softmax we can divide the scores by a TEMPERATURE.
#   * Low temperature (like 0.5)  -> the favourite wins even bigger.
#     The robot is BOLD and predictable.
#   * High temperature (like 3.0) -> the chances get more even.
#     The robot is ADVENTUROUS and more random.
# Chatbots have this same setting, and it is called "temperature" too!
# =====================================================================
title("STEP 9: TEMPERATURE - same scores, different moods")
for temp in [0.5, 1.0, 3.0]:
    print(f"  temperature {temp}:")
    for w, p in zip(demo_words, softmax(demo_scores, temperature=temp)):
        print(f"     {w:5} {p*100:5.1f}%  {bar(p)}")


# =====================================================================
# STEP 10: FORWARD PASS  (the robot reads and guesses)
# ---------------------------------------------------------------------
# "Forward" means information flows forward through the brain:
#
#   word -> one-hot lights -> memory notebook -> scores -> softmax -> chances
#
# We read the whole sentence one word at a time, and keep everything
# we computed along the way, because learning (STEP 12) needs it.
#
# notebooks[-1] is the blank notebook from BEFORE the first word, so
# notebooks[t - 1] always means "the notebook before word t".
# =====================================================================
inputs = tokens[:-1]    # what the robot reads:   every word except the last
targets = tokens[1:]    # what should come next:  every word except the first
# e.g.  'a' -> 'cute',  'cute' -> 'soft',  'soft' -> 'teddy', ...


def forward(brain, words):
    lights, notebooks, chances = {}, {}, {}
    notebooks[-1] = blank_notebook()
    for t, word in enumerate(words):
        lights[t] = one_hot(word)
        notebooks[t] = update_memory(brain, word, notebooks[t - 1])
        chances[t] = guess_chances(brain, notebooks[t])
    return lights, notebooks, chances


def show_guesses(brain, heading):
    title(heading)
    _, _, chances = forward(brain, inputs)
    correct = 0
    for t, (word, answer) in enumerate(zip(inputs, targets)):
        guess = number_to_word[int(np.argmax(chances[t]))]   # highest chance
        is_right = guess == answer
        correct += is_right
        print(f"  after {word!r:11} guess {guess!r:11} "
              f"{chances[t].max()*100:5.1f}%  "
              f"(answer {answer!r}) {'RIGHT' if is_right else 'wrong'}")
    print(f"  Score: {correct} out of {len(inputs)} right")


show_guesses(brain, "STEP 10: FORWARD PASS - guesses BEFORE learning (random knobs)")
print(f"  With {VOCAB_SIZE} words, a random guess is right about "
      f"1 in {VOCAB_SIZE} times ({100 / VOCAB_SIZE:.1f}%).")


# =====================================================================
# STEP 11: LOSS  (the "how wrong was I?" score)
# ---------------------------------------------------------------------
# We need ONE number that says how badly the robot did. It is called
# the LOSS. Lower is better, and 0 would be perfect.
#
# Our loss (called "cross-entropy") only looks at the chance the robot
# gave to the CORRECT word:
#     gave it 100%  -> loss 0     (perfect, no surprise)
#     gave it 50%   -> loss 0.69
#     gave it 1%    -> loss 4.6   (very surprised = big penalty)
#
#     loss = -log(chance given to the correct word)
#
# Think of it as "how SURPRISED was the robot by the right answer?"
#
# We take the AVERAGE surprise per word. That way a long sentence and
# a short sentence give losses of the same size, so the same
# LEARNING_RATE works for both.
# A robot that guesses completely at random scores about log(VOCAB_SIZE).
# =====================================================================
def compute_loss(chances, targets):
    total_surprise = -sum(np.log(chances[t][word_to_number[answer]])
                          for t, answer in enumerate(targets))
    return total_surprise / len(targets)


title("STEP 11: LOSS - how surprised is the robot by the right answer?")
for p in [1.0, 0.5, 1 / VOCAB_SIZE, 0.01]:
    print(f"  correct word got {p*100:5.1f}%  ->  loss {-np.log(p) + 0.0:.2f}")
print(f"  Random guessing ({VOCAB_SIZE} words) scores about {np.log(VOCAB_SIZE):.2f}.")


# =====================================================================
# STEP 12: BACKPROPAGATION  (the blame game)
# ---------------------------------------------------------------------
# BACKPROPAGATION is a blame game played backwards. Starting from the
# mistake, we walk BACKWARD through the brain and ask every knob:
#     "If I turn you a tiny bit, does the loss go up or down,
#      and by how much?"
# That answer is called the knob's GRADIENT (think of a slope).
# Because the notebook was passed from word to word, the blame also
# flows backward through time: "backpropagation through time".
# =====================================================================
def backward(brain, targets, lights, notebooks, chances):
    # Every knob's "blame" starts at zero.
    grads = {name: np.zeros_like(knobs) for name, knobs in brain.items()}
    blame_from_future = blank_notebook()

    # Walk BACKWARD: last word first.
    for t in reversed(range(len(targets))):
        # How wrong were the chances? (softmax + loss together give this
        # simple rule: chances, minus 1 for the correct word.
        # We divide by the number of words because the loss is an average.)
        score_blame = chances[t].copy()
        score_blame[word_to_number[targets[t]]] -= 1
        score_blame /= len(targets)

        # Blame for the "guess" knobs
        grads["W_guess"] += np.outer(score_blame, notebooks[t])
        grads["bias_guess"] += score_blame

        # Blame flowing into the notebook: from this word's guess AND
        # from later words that used this notebook
        notebook_blame = brain["W_guess"].T @ score_blame + blame_from_future

        # Undo the tanh squeeze (its slope is 1 - output^2)
        before_squeeze = (1 - notebooks[t] ** 2) * notebook_blame

        # Blame for the "word" and "memory" knobs
        grads["bias_memory"] += before_squeeze
        grads["W_word"] += np.outer(before_squeeze, lights[t])
        grads["W_memory"] += np.outer(before_squeeze, notebooks[t - 1])

        # Pass the blame back to the previous word's notebook
        blame_from_future = brain["W_memory"].T @ before_squeeze

    return grads


# =====================================================================
# STEP 13: GRADIENT DESCENT  (walking downhill)
# ---------------------------------------------------------------------
# Imagine standing blindfolded on a hill. The loss is your height and
# you want to reach the valley (lowest loss). You feel which way the
# ground slopes and take a small step DOWNHILL. Repeat many times and
# you reach the bottom.
#
#   * LEARNING_RATE = how big each step is.
#       Too big   -> you jump over the valley and bounce around.
#       Too small -> it takes forever.
#   * EPOCH = reading the whole sentence once.
#   * GRADIENT CLIPPING = a seat belt. If a step would be huge, we
#     cap it at CLIP_LIMIT so the robot never jumps wildly.
# =====================================================================
def step_downhill(brain, grads):
    for name in brain:
        np.clip(grads[name], -CLIP_LIMIT, CLIP_LIMIT, out=grads[name])  # seat belt
        brain[name] -= LEARNING_RATE * grads[name]    # minus = go DOWNHILL


def epochs_to_print():
    """Spread the progress lines out, with more near the start
    (where the loss drops fastest)."""
    spread = np.geomspace(1, EPOCHS, num=max(TRAINING_PRINTS, 1))
    return set(np.round(spread).astype(int))


title("STEP 12 & 13: TRAINING - guess, check, fix knobs, repeat")
print_at = epochs_to_print()
first_loss = None
for epoch in range(1, EPOCHS + 1):
    lights, notebooks, chances = forward(brain, inputs)          # 1. guess
    loss = compute_loss(chances, targets)                        # 2. how wrong?
    grads = backward(brain, targets, lights, notebooks, chances)  # 3. blame
    step_downhill(brain, grads)                                  # 4. fix knobs

    first_loss = first_loss or loss
    if epoch in print_at:
        print(f"  epoch {epoch:{len(str(EPOCHS))}d}   loss = {loss:8.4f}   "
              f"{bar(loss / first_loss)}")

print("  The bar shrinking means the robot is making fewer mistakes!")


# =====================================================================
# STEP 14: INFERENCE  (using the trained robot)
# ---------------------------------------------------------------------
# Training is over and the knobs are frozen. Using a trained model to
# make guesses is called INFERENCE. Same forward pass, no more learning.
# =====================================================================
show_guesses(brain, "STEP 14: INFERENCE - guesses AFTER learning")

# Let's look inside the robot's head for one guess
peek = inputs[:PEEK_WORDS]
title(f"A PEEK INSIDE: after reading '{' '.join(peek)}', what's next?")
_, _, chances = forward(brain, peek)
last = chances[len(peek) - 1]
for i in np.argsort(last)[::-1][:TOP_GUESSES_TO_SHOW]:     # biggest chance first
    print(f"  {number_to_word[i]!r:11} {last[i]*100:6.2f}%  {bar(last[i])}")

title(f"THE MEMORY NOTEBOOK (first {NOTEBOOK_NUMBERS_TO_SHOW} of its "
      f"{MEMORY_SIZE} numbers) after each word")
_, notebooks, _ = forward(brain, inputs)
for t, word in enumerate(inputs):
    print(f"  after {word!r:11} notebook = {short(notebooks[t])}")
print("  Every word changes the notebook. That is the robot remembering!")


# =====================================================================
# STEP 15: GENERATION  (the robot writes by itself)
# ---------------------------------------------------------------------
# Give the robot just the first word. It guesses the next word, then
# we feed that guess back in as its new input, again and again, until
# it ends the sentence. This is exactly how chatbots write: one token
# at a time.
#
# Two ways to pick a word:
#   * GREEDY: always pick the word with the highest chance.
#   * DICE (sampling): roll a weighted dice using the chances, so the
#     answer can be different each time. Temperature changes the dice.
# =====================================================================
def generate(brain, start_word, mode="greedy", temperature=1.0, max_words=None):
    max_words = max_words or MAX_WORDS or 2 * len(tokens)
    notebook = blank_notebook()
    word, story = start_word, [start_word]
    for _ in range(max_words):
        notebook = update_memory(brain, word, notebook)
        chances = guess_chances(brain, notebook, temperature)
        if mode == "greedy":
            number = int(np.argmax(chances))
        else:
            number = int(dice.choice(VOCAB_SIZE, p=chances))
        word = number_to_word[number]
        story.append(word)
        if word in END_OF_SENTENCE:
            break
    return " ".join(story)


start = START_WORD or tokens[0]

title("STEP 15: GENERATION - the robot writes on its own")
print(f"  greedy, start {start!r}:")
print(f"     {generate(brain, start)}")
for temp in DICE_TEMPERATURES:
    print(f"  dice, temperature {temp}, start {start!r}:")
    print(f"     {generate(brain, start, mode='dice', temperature=temp)}")
print("  The hotter the temperature, the more surprising the words get!")


# =====================================================================
# STEP 16: OVERFITTING  (memorising vs understanding)
# ---------------------------------------------------------------------
# Our robot learned ONE sentence perfectly. But has it understood
# English? No! It has only MEMORISED this sentence, like learning one
# test's answers by heart. Start it on a different word and it may
# write nonsense. Memorising the training data without learning the
# general idea is called OVERFITTING.
# Real models avoid it by reading huge amounts of different text.
# =====================================================================
title("STEP 16: OVERFITTING - the robot only knows ONE sentence")
odd_starts = [vocab[len(vocab) // 2], vocab[-2], vocab[-1]]
for word in odd_starts:
    print(f"  starting from {word!r:11}: {generate(brain, word)}")
print("  It continues the one sentence it memorised. It can't write")
print("  anything new because it has never seen anything else.")


# =====================================================================
# THINGS TO TRY  (be a scientist: change one SETTING, run it, compare!)
# =====================================================================
# 1. LEARNING_RATE = 2.0   -> does the loss bounce instead of shrinking?
# 2. LEARNING_RATE = 0.001 -> how slowly does it learn now?
# 3. EPOCHS = 20           -> is the robot ready yet?
# 4. MEMORY_SIZE = 2       -> is a tiny notebook still enough?
# 5. SEED = 1              -> does a different start change the ending?
# 6. MEMORY CHALLENGE: set
#       SENTENCE = "a cute teddy bear is reading. a sleepy teddy bear is snoring."
#    After "is", the right word is "reading" OR "snoring". Only a robot
#    that REMEMBERS "cute" or "sleepy" from earlier can get it right.
#    That is the whole reason the hidden state exists!
