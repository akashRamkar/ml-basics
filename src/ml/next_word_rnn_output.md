============================================================

1. # VOCABULARY
   0: 'a'
   1: 'cute'
   2: 'soft'
   3: 'teddy'
   4: 'bear'
   5: 'is'
   6: 'reading'
   7: '.'

============================================================ 2. ONE-HOT ENCODING
============================================================
'a' -> [1 0 0 0 0 0 0 0]
'teddy' -> [0 0 0 1 0 0 0 0]
'bear' -> [0 0 0 0 1 0 0 0]

============================================================ 3. SOFTMAX
============================================================
raw scores : [2. 1. 0.1]
softmax : [0.659 0.242 0.099] (sum = 1.0)

============================================================ 4. PREDICTIONS BEFORE TRAINING (random weights)
============================================================
after 'a' predict 'reading' p=0.13 (true: 'cute') --
after 'cute' predict 'is' p=0.13 (true: 'soft') --
after 'soft' predict '.' p=0.13 (true: 'teddy') --
after 'teddy' predict 'reading' p=0.14 (true: 'bear') --
after 'bear' predict 'teddy' p=0.13 (true: 'is') --
after 'is' predict 'bear' p=0.13 (true: 'reading') --
after 'reading' predict 'reading' p=0.13 (true: '.') --

============================================================ 5. TRAINING
============================================================
epoch 1 loss = 14.6734
epoch 50 loss = 0.2039
epoch 100 loss = 0.0705
epoch 200 loss = 0.0294
epoch 500 loss = 0.0104

============================================================ 6. PREDICTIONS AFTER TRAINING
============================================================
after 'a' predict 'cute' p=1.00 (true: 'cute') OK
after 'cute' predict 'soft' p=1.00 (true: 'soft') OK
after 'soft' predict 'teddy' p=1.00 (true: 'teddy') OK
after 'teddy' predict 'bear' p=1.00 (true: 'bear') OK
after 'bear' predict 'is' p=1.00 (true: 'is') OK
after 'is' predict 'reading' p=1.00 (true: 'reading') OK
after 'reading' predict '.' p=1.00 (true: '.') OK

============================================================ 7. HIDDEN STATE (first 6 of 16 numbers) at each step
============================================================
after 'a' h = [-0.79 0.54 -0.76 0.32 -0.69 0.82]
after 'cute' h = [ 0.86 0.83 0.88 -0.69 0.16 0.94]
after 'soft' h = [-0.93 0.94 0.74 -0.74 0.92 -0.63]
after 'teddy' h = [ 0.94 -0.92 -0.6 -0.41 -0.97 0.85]
after 'bear' h = [ 0.92 0.06 0.96 -0.86 0.32 -0.9 ]
after 'is' h = [-0.98 -0.9 -0.98 0.66 -0.96 -0.93]
after 'reading' h = [-0.17 -0.91 -0.96 -0.91 0.88 -0.71]

============================================================ 8. GENERATION from 'a'
============================================================
a cute soft teddy bear is reading .
(ML) akashramkar@Akashs-MacBook-Air ml %
git remote add origin https://github.com/akashRamkar/ml-basics.git
(ML) akashramkar@Akashs-MacBook-Air ml % git branch -M main
(ML) akashramkar@Akashs-MacBook-Air ml % uv run next_word_rnn.py

================================================================
STEP 1: RANDOM SEED - same dice rolls every time
================================================================
Seed = 42, so your results will match this printout exactly.

================================================================
STEP 2: TOKENIZATION - cut the sentence into word bricks
================================================================
Sentence : A cute soft teddy bear is reading.
Tokens : ['a', 'cute', 'soft', 'teddy', 'bear', 'is', 'reading', '.']

================================================================
STEP 3: VOCABULARY - every word gets a seat number
================================================================
seat 0 -> 'a'
seat 1 -> 'cute'
seat 2 -> 'soft'
seat 3 -> 'teddy'
seat 4 -> 'bear'
seat 5 -> 'is'
seat 6 -> 'reading'
seat 7 -> '.'

================================================================
STEP 4: ONE-HOT ENCODING - a row of light switches
================================================================
'a' -> [1 0 0 0 0 0 0 0]
'teddy' -> [0 0 0 1 0 0 0 0]
'bear' -> [0 0 0 0 1 0 0 0]
'.' -> [0 0 0 0 0 0 0 1]

================================================================
STEP 5: NEURONS, WEIGHTS & BIAS - the robot's knobs
================================================================
The robot's brain has 536 knobs, all set randomly.
(Big AI models like ChatGPT have BILLIONS of these knobs!)
First 5 knobs in W_word: [ 0.05 -0.014 0.065 0.152 -0.023]

================================================================
STEP 6: ACTIVATION (tanh) - squeeze any number into -1 ... +1
================================================================
tanh( -100) = -1.00
tanh( -2) = -0.96
tanh( -1) = -0.76
tanh( 0) = +0.00
tanh( 1) = +0.76
tanh( 2) = +0.96
tanh( 100) = +1.00

================================================================
STEP 7: HIDDEN STATE - the robot's memory notebook
================================================================
blank notebook : [0. 0. 0. 0. 0. 0.] ... (16 numbers)
after reading 'a' : [ 0.05 -0.05 -0.1 -0.05 0. 0.07] ...
(Random knobs for now, so these notes don't mean anything yet.)

================================================================
STEP 8: SOFTMAX - share 100% among the words
================================================================
bear score 2.0 -> 65.9% ####################..........
cat score 1.0 -> 24.2% #######.......................
car score 0.1 -> 9.9% ###...........................
Total = 100%

================================================================
STEP 9: TEMPERATURE - same scores, different moods
================================================================
temperature 0.5:
bear 86.4% ##########################....
cat 11.7% ####..........................
car 1.9% #.............................
temperature 1.0:
bear 65.9% ####################..........
cat 24.2% #######.......................
car 9.9% ###...........................
temperature 3.0:
bear 44.5% #############.................
cat 31.9% ##########....................
car 23.6% #######.......................

================================================================
STEP 10: FORWARD PASS - guesses BEFORE learning (random knobs)
================================================================
after 'a' guess 'reading' 12.9% (answer 'cute') wrong
after 'cute' guess 'is' 13.5% (answer 'soft') wrong
after 'soft' guess '.' 13.0% (answer 'teddy') wrong
after 'teddy' guess 'reading' 13.7% (answer 'bear') wrong
after 'bear' guess 'teddy' 13.4% (answer 'is') wrong
after 'is' guess 'bear' 13.3% (answer 'reading') wrong
after 'reading' guess 'reading' 13.4% (answer '.') wrong
Score: 0 out of 7 right
With 8 words, a random guess is right about 1 in 8 times (12.5%).

================================================================
STEP 11: LOSS - how surprised is the robot by the right answer?
================================================================
correct word got 100.0% -> loss 0.00
correct word got 50.0% -> loss 0.69
correct word got 12.5% -> loss 2.08
correct word got 1.0% -> loss 4.61

================================================================
STEP 12 & 13: TRAINING - guess, check, fix knobs, repeat
================================================================
epoch 1 loss = 14.6734 #############################.
epoch 10 loss = 11.3128 #######################.......
epoch 50 loss = 0.2039 ..............................
epoch 100 loss = 0.0705 ..............................
epoch 200 loss = 0.0294 ..............................
epoch 500 loss = 0.0104 ..............................
The bar shrinking means the robot is making fewer mistakes!

================================================================
STEP 14: INFERENCE - guesses AFTER learning
================================================================
after 'a' guess 'cute' 99.8% (answer 'cute') RIGHT
after 'cute' guess 'soft' 99.9% (answer 'soft') RIGHT
after 'soft' guess 'teddy' 99.9% (answer 'teddy') RIGHT
after 'teddy' guess 'bear' 99.9% (answer 'bear') RIGHT
after 'bear' guess 'is' 99.9% (answer 'is') RIGHT
after 'is' guess 'reading' 99.9% (answer 'reading') RIGHT
after 'reading' guess '.' 99.9% (answer '.') RIGHT
Score: 7 out of 7 right

================================================================
A PEEK INSIDE: after reading 'a cute soft teddy', what's next?
================================================================
'bear' 99.86% ##############################
'.' 0.05% ..............................
'cute' 0.03% ..............................
'soft' 0.02% ..............................
'reading' 0.02% ..............................
'teddy' 0.01% ..............................
'a' 0.01% ..............................
'is' 0.00% ..............................

================================================================
THE MEMORY NOTEBOOK (first 6 of its 16 numbers) after each word
================================================================
after 'a' notebook = [-0.79 0.54 -0.76 0.32 -0.69 0.82]
after 'cute' notebook = [ 0.86 0.83 0.88 -0.69 0.16 0.94]
after 'soft' notebook = [-0.93 0.94 0.74 -0.74 0.92 -0.63]
after 'teddy' notebook = [ 0.94 -0.92 -0.6 -0.41 -0.97 0.85]
after 'bear' notebook = [ 0.92 0.06 0.96 -0.86 0.32 -0.9 ]
after 'is' notebook = [-0.98 -0.9 -0.98 0.66 -0.96 -0.93]
after 'reading' notebook = [-0.17 -0.91 -0.96 -0.91 0.88 -0.71]
Every word changes the notebook. That is the robot remembering!

================================================================
STEP 15: GENERATION - the robot writes on its own
================================================================
greedy, start 'a' : a cute soft teddy bear is reading .
dice, temperature 1.0, start 'a' : a cute soft teddy bear is reading .
dice, temperature 5.0, start 'a' : a bear .
At temperature 5 the robot gets so adventurous it skips words!

================================================================
STEP 16: OVERFITTING - the robot only knows ONE sentence
================================================================
starting from 'bear' : bear is reading .
starting from 'is' : is reading .
starting from '.' : . cute soft teddy bear is reading .
It continues the one sentence it memorised. It can't write
anything new because it has never seen anything else.
