# Legacy experiment: retained with limitations

The original repository reported the following values from an image-level
70/15/15 split:

| Configuration | Accuracy | Macro F1 |
| --- | ---: | ---: |
| InceptionV3 baseline | 0.8802 | 0.7931 |
| InceptionV3 + CBAM + FiLM + regularization | 0.9088 | 0.8363 |

These numbers are historical records, not validated benchmarks. Reproducing
the original split from the official 10,015-row metadata reveals that 1,008
of 7,470 lesions appear in more than one partition: 485 overlap between train
and validation, 512 between train and test, and 115 between validation and
test. The three pair counts are not additive because some lesions occur in all
three partitions.

The old report also stated a McNemar result, but the repository did not retain
the two models' paired predictions or code for that test. The value therefore
cannot be audited and is not carried forward as evidence.

The public implementation addresses three concrete problems discovered during
curation:

- every `lesion_id` is confined to one split;
- an enabled Inception auxiliary head is resized to seven classes;
- DropBlock derives its sampling probability from feature-map and block size.

A fresh grouped rerun is required before publishing comparative performance.

