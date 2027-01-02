![Marinelli](../assets/cover.svg)

# Marinelli

**Marinelli is a research system for creating digital replicas of people.** The first module focuses on voice identity and delivery. Can you recognize the speaker describing an ordinary breakfast, without seeing their face or hearing a familiar line? Does that identity persist when the speaker switches languages or addresses a crowd?

The current code covers voice profiles, acoustic adaptation, prosody, take selection and mixing. Facial expression, gesture and behavior remain research directions.

### Speech outside the scene

Run `python3 neutral.py` to aggregate [27 neutral speech trials](../data/neutral.csv). We paired two Russian texts with three text–seed combinations, using a fixed voice sample per condition and no scene prompt. For the eight-episode adapter, changing the reference raised mean speaker similarity from 0.452 to 0.496. Training with an additional latent speaker loss yielded 0.489 with the second reference. These are exploratory cosine scores. Listening tests remain essential. The [method notes](identity.md) explain why these scores cannot be compared directly with the dubbing experiment below.

[Russian overview](../README.md) · [Measurements](../data/paired.csv) · [Experiment code](../Marinelli-LoRA/)

## Reproduce the comparison

Run the following from the repository root with Python 3.9 or later. These commands use only the standard library and require no network access.

```sh
python3 demo.py
python3 -m unittest discover -s tests
```

The dataset contains 27 observations from three scenes and three seeds, each rendered with the baseline and two acoustic LoRA checkpoints. The same text and conditioning were used within each comparison. The adapter was trained on 82 clips from episodes 1–6, with nine clips from episode 7 for validation. Episode 8 supplied the test scenes.

| System | Speaker similarity ↑ | Pitch contour error ↓ | Pitch transition error ↓ | ASR matches |
|---|---:|---:|---:|---:|
| Baseline | 0.6178 | 2.54 | 3.38 | 6/9 |
| Step 40 | 0.6030 | 2.59 | 2.78 | 6/9 |
| Step 100 | 0.6245 | 3.28 | 5.18 | 7/9 |

Pitch errors are in semitones. Step 100 beat the baseline on speaker similarity in six matched comparisons and on pitch contour in two. The sample is small. Acoustic similarity can reflect shared room noise, and correct ASR output can conceal word stress errors. The experiment does not establish a general winner.

## Studio code

The [training code](../Marinelli-LoRA/train.py) adapts the last six layers of the acoustic estimator. The [sequence selector](../Marinelli-LoRA/sequence100.py) scores adjacent takes together. The [mixer](../studio/stems.py) aligns role stems to the source timeline. These are research scripts that require a prepared local workspace, media you are authorized to use, separate models and project-specific metadata. The public dataset supports metric aggregation only.

This project is independent of Luca Marinelli and has no affiliation with or endorsement from him. No actor recordings, subtitle files, voice embeddings or trained adapters are distributed. Obtain the necessary rights and permissions for any material and voice you use. Label synthetic speech clearly.
