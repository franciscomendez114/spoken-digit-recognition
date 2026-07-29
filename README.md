# spoken-digit-recognition

Speaker-independent spoken digit classification on [AudioMNIST](https://www.kaggle.com/datasets/sripaadsrinivasan/audio-mnist). Audio is converted to log-mel spectrograms and classified with a ResNet-18 trained from scratch in PyTorch.

**99.7% accuracy on 12 speakers the model never heard during training.**

## Why "speaker-independent" matters

AudioMNIST contains 30,000 recordings: 60 speakers × 10 digits × 50 repetitions. A naive random train/test split puts *the same speaker saying the same digit* on both sides of the split, so the model can score well by recognizing voices rather than digits. Any accuracy reported that way is inflated and doesn't tell you whether the model would work on a new person.

This project splits by **speaker**, using `GroupShuffleSplit` with the speaker ID as the group:

| | Speakers | Samples |
|---|---|---|
| Train | 48 | 24,000 |
| Test | 12 | 6,000 |

The notebook asserts zero speaker overlap between the two sets and prints the check, so the result is reproducible and verifiable.

## Approach

**Feature extraction.** Each 48 kHz WAV file is loaded with `librosa` and converted to a 128-band mel spectrogram, then to a log (dB) scale. Clip lengths vary, producing spectrograms between 28 and 94 frames wide, so all are zero-padded along the time axis to a fixed 128 × 94 input.

**Model.** A standard `torchvision` ResNet-18 with randomly initialized weights (no ImageNet pretraining), with the first convolution modified from 3 input channels to 1 to accept single-channel spectrograms. The spectrogram is treated as an image and the residual architecture does the rest.

**Training.**

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 0.01 |
| Scheduler | Cosine annealing, per-batch, → 5e-5 |
| Loss | Cross-entropy |
| Batch size | 64 |
| Epochs | 6 |
| Gradient clipping | max-norm 1.0 |

Training takes roughly two minutes on a single Colab T4.

## Results

Final test accuracy on held-out speakers: **99.7%** (test loss 0.009).

Per-class precision, recall, and F1 are all 0.99–1.00 across every digit, with 600 test samples per class. The confusion matrix is essentially diagonal; the few errors that remain are scattered rather than concentrated in one confusable pair.

| Epoch | Train loss | Test loss | Test accuracy |
|---|---|---|---|
| 1 | 0.1187 | 0.1181 | 97.70% |
| 2 | 0.0170 | 0.0320 | 98.97% |
| 3 | 0.0053 | 0.0394 | 98.80% |
| 4 | 0.0015 | 0.0113 | 99.68% |
| 5 | 0.0006 | 0.0091 | 99.68% |
| 6 | 0.0005 | 0.0093 | 99.70% |

## Honest limitations

- **The task is easy.** AudioMNIST is clean studio audio of isolated digits with 10 balanced classes and plenty of training data. High accuracy here says the pipeline is correct; it does not imply the model would survive noise, telephone-quality audio, or continuous speech.
- **This is not speech recognition.** It is 10-way classification of single spoken words, not transcription of arbitrary speech.
- **Recording-condition shift is untested at scale.** Held-out speakers still share the dataset's microphone and recording environment. A different mic, room, or sample rate is a domain shift this evaluation does not measure.
- **Fixed-width padding** assumes all clips fit within 94 frames, which holds for this dataset but would need revisiting elsewhere.
- **Single split.** Results come from one 48/12 speaker split. `GroupKFold` would give a variance estimate; at 99.7% there was little left to resolve.

## Running it

The notebook is written for Google Colab with GPU enabled.

```
librosa
torch
torchvision
scikit-learn
pandas
numpy
matplotlib
seaborn
tqdm
kagglehub
```

The first cells authenticate with Kaggle via `kagglehub` and download the dataset; you'll need a Kaggle account. Update `ROOT` if your cache path differs. Then run top to bottom.

## Possible extensions

- Break accuracy down by speaker accent and gender using the dataset's `audioMNIST_meta.txt` — with headline accuracy saturated, error distribution across demographic groups is the more interesting question.
- Add noise, time-shift, and SpecAugment-style masking to test robustness.
- Compare against a small CNN trained from scratch to see how much of the 99.7% actually requires ResNet-18's capacity.
- Export to ONNX for real-time inference.

## License

MIT
