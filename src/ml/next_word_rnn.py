"""
=====================================================================
   TEDDY THE WORD-GUESSING ROBOT
   A tiny neural network that learns to guess the next word in:

        "A cute soft teddy bear is reading."

   Written so that a 10-year-old can follow along.
   Only needs NumPy.   Run it with:   python next_word_rnn.py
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

import numpy as np


# ---------------------------------------------------------------------
# Little helpers that make the printout pretty. Not part of the ML!
# ---------------------------------------------------------------------
def title(text):
    print("\n" + "=" * 64)
    print("  " + text)
    print("=" * 64)


def bar(probability, width=30):
    """Draw a probability (0 to 1) as a bar of blocks, like a chart."""
    filled = int(round(probability * width))
    return "#" * filled + "." * (width - filled)


# =====================================================================
# STEP 1: RANDOM SEED
# ---------------------------------------------------------------------
# The robot's knobs start in random positions (like shaking a box of
# dice). A "seed" makes the dice land the same way every time we run
# the program, so you always see the same results as your friend.
# Change 42 to another number and the start will be different.
# =====================================================================
np.random.seed(42)

title("STEP 1: RANDOM SEED - same dice rolls every time")
print("  Seed = 42, so your results will match this printout exactly.")


# =====================================================================
# STEP 2: TOKENIZATION  (cutting the sentence into pieces)
# ---------------------------------------------------------------------
# A computer sees a sentence as one long string of letters. We cut it
# into pieces called TOKENS, like snapping a LEGO model into bricks.
# Here every word is a token, and the full stop "." is a token too,
# so the robot can learn when a sentence ENDS.
# =====================================================================
sentence = "A cute soft teddy bear is reading."

tokens = sentence.lower()           # "a cute soft teddy bear is reading."
tokens = tokens.replace(".", " .")  # put a space before "." so it splits off
tokens = tokens.split()             # cut at every space

title("STEP 2: TOKENIZATION - cut the sentence into word bricks")
print(f"  Sentence : {sentence}")
print(f"  Tokens   : {tokens}")


# =====================================================================
# STEP 3: VOCABULARY  (the robot's dictionary)
# ---------------------------------------------------------------------
# The vocabulary is the list of every DIFFERENT word the robot knows.
# Each word gets a number, like seat numbers in a classroom.
# The robot can ONLY ever say words that are in this list.
# =====================================================================
vocab = list(dict.fromkeys(tokens))                  # unique words, same order
word_to_number = {word: i for i, word in enumerate(vocab)}
number_to_word = {i: word for word, i in word_to_number.items()}
VOCAB_SIZE = len(vocab)                              # 8 words

title("STEP 3: VOCABULARY - every word gets a seat number")
for word, number in word_to_number.items():
    print(f"  seat {number}  ->  {word!r}")


# =====================================================================
# STEP 4: ONE-HOT ENCODING  (turning a word into numbers)
# ---------------------------------------------------------------------
# Computers only understand numbers, not words.
# Picture a row of 8 light switches, one for each word in the
# vocabulary. To show a word, we switch ON only that word's light and
# keep every other light OFF.
#
#     'teddy'  ->  [0 0 0 1 0 0 0 0]     (light number 3 is on)
#
# It is called "one-hot" because exactly ONE light is "hot" (on).
# Note: this is just a name tag. It does not tell the robot that
# "teddy" and "bear" go together. The robot has to LEARN that.
# =====================================================================
def one_hot(word):
    lights = np.zeros(VOCAB_SIZE)          # all 8 lights OFF
    lights[word_to_number[word]] = 1.0     # switch ON this word's light
    return lights


title("STEP 4: ONE-HOT ENCODING - a row of light switches")
for word in ["a", "teddy", "bear", "."]:
    print(f"  {word!r:9} -> {one_hot(word).astype(int)}")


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
# Our robot's brain has three sets of knobs:
#   W_word    : looks at the CURRENT word          (input  -> memory)
#   W_memory  : looks at what it REMEMBERS so far  (memory -> memory)
#   W_guess   : turns memory into a guess          (memory -> scores)
# =====================================================================
MEMORY_SIZE = 16     # how many numbers the robot's memory notebook holds

W_word   = np.random.randn(MEMORY_SIZE, VOCAB_SIZE)  * 0.1
W_memory = np.random.randn(MEMORY_SIZE, MEMORY_SIZE) * 0.1
W_guess  = np.random.randn(VOCAB_SIZE, MEMORY_SIZE)  * 0.1
bias_memory = np.zeros(MEMORY_SIZE)
bias_guess  = np.zeros(VOCAB_SIZE)

total_knobs = (W_word.size + W_memory.size + W_guess.size
               + bias_memory.size + bias_guess.size)

title("STEP 5: NEURONS, WEIGHTS & BIAS - the robot's knobs")
print(f"  The robot's brain has {total_knobs} knobs, all set randomly.")
print(f"  (Big AI models like ChatGPT have BILLIONS of these knobs!)")
print(f"  First 5 knobs in W_word: {np.round(W_word[0, :5], 3)}")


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
# The HIDDEN STATE is a notebook of 16 numbers. After every word, the
# robot rewrites its notebook by mixing:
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
def update_memory(word, old_notebook):
    return np.tanh(W_word @ one_hot(word)
                   + W_memory @ old_notebook
                   + bias_memory)


title("STEP 7: HIDDEN STATE - the robot's memory notebook")
blank = np.zeros(MEMORY_SIZE)
print(f"  blank notebook        : {blank[:6]} ... (16 numbers)")
print(f"  after reading 'a'     : {np.round(update_memory('a', blank)[:6], 2) + 0.0} ...")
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
    scores = scores / temperature          # see STEP 9
    scores = scores - np.max(scores)       # safety trick: avoids huge numbers,
                                           # does not change the answer
    positive = np.exp(scores)
    return positive / positive.sum()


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
    chances = softmax(demo_scores, temperature=temp)
    print(f"  temperature {temp}:")
    for w, p in zip(demo_words, chances):
        print(f"     {w:5} {p*100:5.1f}%  {bar(p)}")


# =====================================================================
# STEP 10: FORWARD PASS  (the robot reads and guesses)
# ---------------------------------------------------------------------
# "Forward" means information flows forward through the brain:
#
#   word -> one-hot lights -> memory notebook -> scores -> softmax -> chances
#
# We read the whole sentence one word at a time, keeping the notebook
# so we can use it later when learning.
# =====================================================================
inputs  = tokens[:-1]   # what the robot reads:   a, cute, soft, ..., reading
targets = tokens[1:]    # what should come next:  cute, soft, teddy, ..., .
#   a -> cute,  cute -> soft,  soft -> teddy, ... reading -> .


def forward(words):
    lights, notebooks, chances = {}, {}, {}
    notebooks[-1] = np.zeros(MEMORY_SIZE)       # blank notebook at the start
    for t, word in enumerate(words):
        lights[t] = one_hot(word)
        notebooks[t] = update_memory(word, notebooks[t - 1])
        scores = W_guess @ notebooks[t] + bias_guess
        chances[t] = softmax(scores)
    return lights, notebooks, chances


def show_guesses(heading):
    title(heading)
    _, _, chances = forward(inputs)
    correct = 0
    for t, (word, answer) in enumerate(zip(inputs, targets)):
        guess = number_to_word[int(np.argmax(chances[t]))]  # highest chance
        ok = guess == answer
        correct += ok
        print(f"  after {word!r:10} guess {guess!r:10} "
              f"{chances[t].max()*100:5.1f}%  "
              f"(answer {answer!r}) {'RIGHT' if ok else 'wrong'}")
    print(f"  Score: {correct} out of {len(inputs)} right")


show_guesses("STEP 10: FORWARD PASS - guesses BEFORE learning (random knobs)")
print("  With 8 words, a random guess is right about 1 in 8 times (12.5%).")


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
# =====================================================================
def compute_loss(chances):
    return -sum(np.log(chances[t][word_to_number[targets[t]]])
                for t in range(len(targets)))


title("STEP 11: LOSS - how surprised is the robot by the right answer?")
for p in [1.0, 0.5, 0.125, 0.01]:
    print(f"  correct word got {p*100:5.1f}%  ->  loss {abs(np.log(p)):.2f}")


# =====================================================================
# STEP 12 & 13: BACKPROPAGATION + GRADIENT DESCENT  (learning!)
# ---------------------------------------------------------------------
# BACKPROPAGATION is a blame game played backwards. Starting from the
# mistake, we walk BACKWARD through the brain and ask every knob:
#     "If I turn you a tiny bit, does the loss go up or down,
#      and by how much?"
# That answer is called the knob's GRADIENT (think of a slope).
# Because the notebook was passed from word to word, the blame also
# flows backward through time: "backpropagation through time".
#
# GRADIENT DESCENT: imagine standing blindfolded on a hill. The loss
# is your height and you want to reach the valley (lowest loss). You
# feel which way the ground slopes and take a small step DOWNHILL.
# Repeat many times and you reach the bottom.
#
#   * LEARNING RATE = how big each step is.
#       Too big   -> you jump over the valley and bounce around.
#       Too small -> it takes forever.
#   * EPOCH = reading the whole sentence once. We do 500 epochs.
#   * GRADIENT CLIPPING = a seat belt. If a step would be huge, we
#     cap it so the robot never jumps wildly.
# =====================================================================
LEARNING_RATE = 0.1
EPOCHS = 500

title("STEP 12 & 13: TRAINING - guess, check, fix knobs, repeat")
for epoch in range(1, EPOCHS + 1):

    # ---- 1. Forward pass: read the sentence and guess ----
    lights, notebooks, chances = forward(inputs)

    # ---- 2. Loss: how wrong were we? ----
    loss = compute_loss(chances)

    # ---- 3. Backpropagation: find each knob's gradient ----
    # Start every knob's "blame" at zero.
    grad_W_word   = np.zeros_like(W_word)
    grad_W_memory = np.zeros_like(W_memory)
    grad_W_guess  = np.zeros_like(W_guess)
    grad_b_memory = np.zeros_like(bias_memory)
    grad_b_guess  = np.zeros_like(bias_guess)
    blame_from_future = np.zeros(MEMORY_SIZE)

    # Walk BACKWARD: last word first.
    for t in reversed(range(len(inputs))):
        # How wrong were the chances? (softmax + loss together give this
        # simple rule: chances minus 1 for the correct word)
        score_blame = chances[t].copy()
        score_blame[word_to_number[targets[t]]] -= 1

        # Blame for the "guess" knobs
        grad_W_guess += np.outer(score_blame, notebooks[t])
        grad_b_guess += score_blame

        # Blame flowing into the notebook: from this word's guess AND
        # from later words that used this notebook
        notebook_blame = W_guess.T @ score_blame + blame_from_future

        # Undo the tanh squeeze (its slope is 1 - output^2)
        before_squeeze = (1 - notebooks[t] ** 2) * notebook_blame

        # Blame for the "word" and "memory" knobs
        grad_b_memory += before_squeeze
        grad_W_word   += np.outer(before_squeeze, lights[t])
        grad_W_memory += np.outer(before_squeeze, notebooks[t - 1])

        # Pass the blame back to the previous word's notebook
        blame_from_future = W_memory.T @ before_squeeze

    # ---- 4. Gradient descent: step downhill ----
    for knob, grad in [(W_word, grad_W_word), (W_memory, grad_W_memory),
                       (W_guess, grad_W_guess), (bias_memory, grad_b_memory),
                       (bias_guess, grad_b_guess)]:
        np.clip(grad, -5, 5, out=grad)     # seat belt (gradient clipping)
        knob -= LEARNING_RATE * grad       # minus = go DOWNHILL

    if epoch in (1, 10, 50, 100, 200, 500):
        print(f"  epoch {epoch:3d}   loss = {loss:7.4f}   {bar(min(loss / 15, 1))}")

print("  The bar shrinking means the robot is making fewer mistakes!")


# =====================================================================
# STEP 14: INFERENCE  (using the trained robot)
# ---------------------------------------------------------------------
# Training is over and the knobs are frozen. Using a trained model to
# make guesses is called INFERENCE. Same forward pass, no more learning.
# =====================================================================
show_guesses("STEP 14: INFERENCE - guesses AFTER learning")


# Let's look inside the robot's head for one guess
title("A PEEK INSIDE: after reading 'a cute soft teddy', what's next?")
_, notebooks, chances = forward(["a", "cute", "soft", "teddy"])
last = chances[3]
for i in np.argsort(last)[::-1]:          # biggest chance first
    print(f"  {number_to_word[i]!r:10} {last[i]*100:6.2f}%  {bar(last[i])}")

title("THE MEMORY NOTEBOOK (first 6 of its 16 numbers) after each word")
_, notebooks, _ = forward(inputs)
for t, word in enumerate(inputs):
    print(f"  after {word!r:10} notebook = {np.round(notebooks[t][:6], 2) + 0.0}")
print("  Every word changes the notebook. That is the robot remembering!")


# =====================================================================
# STEP 15: GENERATION  (the robot writes by itself)
# ---------------------------------------------------------------------
# Give the robot just the first word. It guesses the next word, then
# we feed that guess back in as its new input, again and again, until
# it says "." This is exactly how chatbots write: one token at a time.
#
# Two ways to pick a word:
#   * GREEDY: always pick the word with the highest chance.
#   * DICE (sampling): roll a weighted dice using the chances, so the
#     answer can be different each time. Temperature changes the dice.
# =====================================================================
def generate(first_word, mode="greedy", temperature=1.0, max_words=12):
    notebook = np.zeros(MEMORY_SIZE)
    word, story = first_word, [first_word]
    for _ in range(max_words):
        notebook = update_memory(word, notebook)
        chances = softmax(W_guess @ notebook + bias_guess, temperature)
        if mode == "greedy":
            word = number_to_word[int(np.argmax(chances))]
        else:
            word = number_to_word[int(np.random.choice(VOCAB_SIZE, p=chances))]
        story.append(word)
        if word == ".":
            break
    return " ".join(story)


title("STEP 15: GENERATION - the robot writes on its own")
print(f"  greedy,               start 'a' : {generate('a')}")
for temp in [1.0, 5.0]:
    print(f"  dice, temperature {temp}, start 'a' : "
          f"{generate('a', mode='dice', temperature=temp)}")
print("  At temperature 5 the robot gets so adventurous it skips words!")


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
print(f"  starting from 'bear' : {generate('bear')}")
print(f"  starting from 'is'   : {generate('is')}")
print(f"  starting from '.'    : {generate('.')}")
print("  It continues the one sentence it memorised. It can't write")
print("  anything new because it has never seen anything else.")


# =====================================================================
# THINGS TO TRY  (be a scientist: change one thing, run it, compare!)
# =====================================================================
# 1. Set LEARNING_RATE = 2.0 -> does the loss bounce instead of shrinking?
# 2. Set LEARNING_RATE = 0.001 -> how slowly does it learn now?
# 3. Set EPOCHS = 20 -> is the robot ready yet?
# 4. Set MEMORY_SIZE = 2 -> is a tiny notebook still enough?
# 5. MEMORY CHALLENGE: change the sentence to
#       "a cute teddy bear is reading. a sleepy teddy bear is snoring."
#    After "is", the right word is "reading" OR "snoring". Only a robot
#    that REMEMBERS "cute" or "sleepy" from earlier can get it right.
#    That is the whole reason the hidden state exists!