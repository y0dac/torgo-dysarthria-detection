# Voice or room? Full script

## Slide 1
**SPEAKER 1 (Amgad) (~20 s)**

Good morning. We are Amgad, Eyad and Ahmad. In Phase 2 we built a model that detects dysarthria, a speech disorder, from one short recording. In Phase 3 we asked a harder question: is it hearing the voice, or the room?

## Slide 2
**SPEAKER 1 (Amgad) (~30 s)**

Our Phase 2 baseline uses 137 sound features and an SVM, and it scored an AUC of 0.85. But we found a weak point. We split the data by recording session, not by person. So five of our six test sessions came from people the model had already heard in training. One small function fixes it: F03S02 and F03S03 are both person F03. With truly new people, the same baseline drops to 0.69.

## Slide 3
**SPEAKER 1 (Amgad) (~30 s)**

The second problem was hidden in one argument. In Phase 2 we gave the denoiser a noise sample, but with stationary set to False the library ignores it. So our first change, P, is a real noise profile: we take the silence around the speech, use it as the noise sample, and set stationary to True. Now Eyad will show the two other changes.

## Slide 4
**SPEAKER 2 (Eyad) (~30 s)**

Our main idea is S, the noise swap. The 2023 paper we follow warns that TORGO's background noise gives away the label. So we break that link. For every training clip we make one extra copy, and add background noise from a person in the opposite class. A control clip gets dysarthric-side noise, but it is still labelled control. The same noise now appears with both labels, so it should stop being a clue.

## Slide 5
**SPEAKER 2 (Eyad) (~25 s)**

The third change, T, adds eight features about how the person speaks. Dysarthric speech is often slow, with irregular pauses. So we count pauses, measure their length, and count loudness peaks as syllables. We also measure how clear the voice is. We did not tune any model settings, so nothing here comes from tuning.

## Slide 6
**SPEAKER 2 (Eyad) (~35 s)**

So, did it work? Both models use the same clips, the same folds and the same metrics: 25 runs, always on new people. The honest answer is no. The AUC goes from 0.69 to 0.66. The range around that change includes zero, so we cannot claim a gain or a loss. Leaving one person out, the baseline gets 11 of 15 people right and the new model 9. The paper's models get 53 to 73 percent. Ahmad will explain why.

## Slide 7
**SPEAKER 3 (Ahmad) (~25 s)**

We tested all eight combinations of the three changes. Blue bars are normal speech. Orange bars are speech with misleading noise, from the wrong class. P and T change almost nothing. S changes both: every version with S is better on misleading noise, but worse on normal speech. That trade is the clue: when noise stops helping, the normal score drops.

## Slide 8
**SPEAKER 3 (Ahmad) (~35 s)**

And here is why. Each dot is one person. To the left, cleaner recordings. Higher up, the model calls more of their clips dysarthric. Look at MC04: a healthy speaker with a clean recording, called dysarthric almost every time. So we measured just one number, how quiet the background is. With no machine learning, it scores 0.81, better than our SVM's 0.69. Part of the Phase 2 score came from the recording, not from the voice.

## Slide 9
**SPEAKER 3 (Ahmad) (~25 s)**

To sum up: our changes did not raise the score, but our tests showed what the score was made of. The limits: only 15 people, one dataset, and the noise swap doubles the training time. The next step is not a bigger model. It is recording both groups in the same room. Thank you. We are happy to take your questions.
