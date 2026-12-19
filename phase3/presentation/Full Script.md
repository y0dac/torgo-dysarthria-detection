# Voice or room? Full script

## Slide 1
**SPEAKER 1 (Amgad) (~20 s)**

Good morning. We are Amgad, Eyad and Ahmad. In Phase 2 we built a model that detects dysarthria, a speech disorder, from one short recording. In Phase 3 we asked a harder question: is it hearing the voice, or the room?

## Slide 2
**SPEAKER 1 (Amgad) (~30 s)**

Our Phase 2 baseline uses 137 sound features and an SVM, and it scored an AUC of 0.85. But we found a weak point. We split the data by recording session, not by person. So five of our six test sessions came from people the model had already heard in training. One small function fixes it: F03S02 and F03S03 are both person F03. With truly new people, the same baseline drops to 0.69.

## Slide 3
**SPEAKER 1 (Amgad) (~25 s)**

The second problem was hidden in one argument. In Phase 2 we gave the denoiser a noise sample, but with stationary set to False the library ignores it. So our first change, P, is a real noise profile: we take the silence around the speech, use it as the noise sample, and set stationary to True. Now Eyad will show our main idea.

## Slide 4
**SPEAKER 2 (Eyad) (~30 s)**

Our main idea is S, the noise swap. The 2023 paper we follow warns that TORGO's background noise gives away the label. So we break that link. For every training clip we make one extra copy, and add background noise from a person in the opposite class. A control clip gets dysarthric-side noise, but it is still labelled control. The same noise now appears with both labels, so it should stop being a clue.

## Slide 5
**SPEAKER 2 (Eyad) (~30 s)**

On our Phase 2 model, these changes did not raise the score. So for the final model we kept the noise swap and replaced our hand-made features. We use WavLM, a model already trained on a huge amount of speech. We take four of its layers, train one simple classifier on each, and average the four answers. That way we never pick the layer that happens to score best.

## Slide 6
**SPEAKER 2 (Eyad) (~35 s)**

To compare fairly with the paper, we rebuilt four of its methods and ran them on our clips. This is the strongest one, against our final model, always on new people. When the background noise is misleading, the paper's method drops to 0.58. Ours stays at 0.82. That gain is statistically clear. On normal speech our average is higher too, but with 15 people we cannot be sure. And both get 11 of 15 people right. Ahmad will show which part did the work.

## Slide 7
**SPEAKER 3 (Ahmad) (~30 s)**

We tested each part separately. Blue bars are normal speech, orange bars have misleading noise. On normal speech, the noise swap changes almost nothing. On misleading noise, WavLM alone already beats the paper's method, and the noise swap lifts it again, from 0.72 to 0.82. Added to the paper's own method, the swap helps less, and that gain is not certain. So the two parts work best together.

## Slide 8
**SPEAKER 3 (Ahmad) (~35 s)**

Why does noise matter so much? Each dot is one person, scored by our Phase 2 model. To the left, cleaner recordings. Higher up, the model calls more of their clips dysarthric. Look at MC04: a healthy speaker with a clean recording, called dysarthric almost every time. So we measured just one number, how quiet the background is. With no machine learning, it scores 0.81, better than our SVM's 0.69. Part of the Phase 2 score came from the recording, not from the voice.

## Slide 9
**SPEAKER 3 (Ahmad) (~35 s)**

To sum up: the paper warned that the room gives the answer away. Our model is clearly harder to mislead with background noise than the paper's method. On normal speech we are not sure it is better. We had only 15 people, and silence still gives some of the answer away. The next step is not a bigger model. It is recording both groups in the same room. Thank you. We are happy to take your questions.
