# Dataset Statistics

Statistics of the two testbeds, computed from the files that `prepare_adbench.py` and `generate_adbench_adv.py` write (`dataset/<testbed>/data/`). *n*: points; *d*: features; *Outliers*: number of labelled outliers; *Ratio*: outlier ratio in percent.

## ADBench-Classical (47 datasets)

The 47 classical datasets of [ADBench](https://github.com/Minqi824/ADBench). As in ADBench, a dataset with more than 10,000 points is subsampled to 10,000; `prepare_adbench.py` draws a stratified subsample, which keeps the outlier ratio (`--cap-n`, default 10000). *Original n* is the size of the ADBench file; the category is the one given by ADBench.

| # | Dataset | Original *n* | *n* | *d* | Outliers | Ratio (%) | Category |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | ALOI | 49,534 | 10,000 | 27 | 304 | 3.04 | Image |
| 2 | annthyroid | 7,200 | 7,200 | 6 | 534 | 7.42 | Healthcare |
| 3 | backdoor | 95,329 | 10,000 | 196 | 244 | 2.44 | Network |
| 4 | breastw | 683 | 683 | 9 | 239 | 34.99 | Healthcare |
| 5 | campaign | 41,188 | 10,000 | 62 | 1,127 | 11.27 | Finance |
| 6 | cardio | 1,831 | 1,831 | 21 | 176 | 9.61 | Healthcare |
| 7 | Cardiotocography | 2,114 | 2,114 | 21 | 466 | 22.04 | Healthcare |
| 8 | celeba | 202,599 | 10,000 | 39 | 224 | 2.24 | Image |
| 9 | census | 299,285 | 10,000 | 500 | 620 | 6.20 | Sociology |
| 10 | cover | 286,048 | 10,000 | 10 | 96 | 0.96 | Botany |
| 11 | donors | 619,326 | 10,000 | 10 | 593 | 5.93 | Sociology |
| 12 | fault | 1,941 | 1,941 | 27 | 673 | 34.67 | Physical |
| 13 | fraud | 284,807 | 10,000 | 29 | 17 | 0.17 | Finance |
| 14 | glass | 214 | 214 | 7 | 9 | 4.21 | Forensic |
| 15 | Hepatitis | 80 | 80 | 19 | 13 | 16.25 | Healthcare |
| 16 | http | 567,498 | 10,000 | 3 | 39 | 0.39 | Web |
| 17 | InternetAds | 1,966 | 1,966 | 1555 | 368 | 18.72 | Image |
| 18 | Ionosphere | 351 | 351 | 32 | 126 | 35.90 | Oryctognosy |
| 19 | landsat | 6,435 | 6,435 | 36 | 1,333 | 20.71 | Astronautics |
| 20 | letter | 1,600 | 1,600 | 32 | 100 | 6.25 | Image |
| 21 | Lymphography | 148 | 148 | 18 | 6 | 4.05 | Healthcare |
| 22 | magic.gamma | 19,020 | 10,000 | 10 | 3,516 | 35.16 | Physical |
| 23 | mammography | 11,183 | 10,000 | 6 | 232 | 2.32 | Healthcare |
| 24 | mnist | 7,603 | 7,603 | 100 | 700 | 9.21 | Image |
| 25 | musk | 3,062 | 3,062 | 166 | 97 | 3.17 | Chemistry |
| 26 | optdigits | 5,216 | 5,216 | 64 | 150 | 2.88 | Image |
| 27 | PageBlocks | 5,393 | 5,393 | 10 | 510 | 9.46 | Document |
| 28 | pendigits | 6,870 | 6,870 | 16 | 156 | 2.27 | Image |
| 29 | Pima | 768 | 768 | 8 | 268 | 34.90 | Healthcare |
| 30 | satellite | 6,435 | 6,435 | 36 | 2,036 | 31.64 | Astronautics |
| 31 | satimage-2 | 5,803 | 5,803 | 36 | 71 | 1.22 | Astronautics |
| 32 | shuttle | 49,097 | 10,000 | 9 | 715 | 7.15 | Astronautics |
| 33 | skin | 245,057 | 10,000 | 3 | 2,075 | 20.75 | Image |
| 34 | smtp | 95,156 | 10,000 | 3 | 3 | 0.03 | Web |
| 35 | SpamBase | 4,207 | 4,207 | 57 | 1,679 | 39.91 | Document |
| 36 | speech | 3,686 | 3,686 | 400 | 61 | 1.65 | Linguistics |
| 37 | Stamps | 340 | 340 | 9 | 31 | 9.12 | Document |
| 38 | thyroid | 3,772 | 3,772 | 6 | 93 | 2.47 | Healthcare |
| 39 | vertebral | 240 | 240 | 6 | 30 | 12.50 | Biology |
| 40 | vowels | 1,456 | 1,456 | 12 | 50 | 3.43 | Linguistics |
| 41 | Waveform | 3,443 | 3,443 | 21 | 100 | 2.90 | Physics |
| 42 | WBC | 223 | 223 | 9 | 10 | 4.48 | Healthcare |
| 43 | WDBC | 367 | 367 | 30 | 10 | 2.72 | Healthcare |
| 44 | Wilt | 4,819 | 4,819 | 5 | 257 | 5.33 | Botany |
| 45 | wine | 129 | 129 | 13 | 10 | 7.75 | Chemistry |
| 46 | WPBC | 198 | 198 | 33 | 47 | 23.74 | Healthcare |
| 47 | yeast | 1,484 | 1,484 | 8 | 507 | 34.16 | Biology |

14 datasets are subsampled.

## ADBench-Advanced (90 datasets)

Each of the 15 base datasets yields 6 variants: 3 outlier settings (`dependency`, `dependency_strong`, `tight_extreme_cluster`) × 2 deceptions (`noise`, `permute`). The base dataset's inliers are kept and standardized, and max(10, 5% of the inliers) outliers are injected, so all 6 variants of a base dataset have the same *n* and outlier count. `noise` appends 15 Gaussian features (*d* + 15); `permute` keeps *d*. Dataset names are `ADBenchAdv_<Base>_<setting>_<deception>`. `dependency` and `dependency_strong` use the same generator with different seeds.

| # | Base dataset | Inliers | Outliers | *n* | Ratio (%) | *d* (`permute`) | *d* (`noise`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Annthyroid | 6,595 | 329 | 6,924 | 4.75 | 21 | 36 |
| 2 | Cardiotocography | 1,648 | 82 | 1,730 | 4.74 | 21 | 36 |
| 3 | Glass | 205 | 10 | 215 | 4.65 | 7 | 22 |
| 4 | HeartDisease | 150 | 10 | 160 | 6.25 | 13 | 28 |
| 5 | PageBlocks | 4,883 | 244 | 5,127 | 4.76 | 10 | 25 |
| 6 | PenDigits | 9,848 | 492 | 10,340 | 4.76 | 16 | 31 |
| 7 | Pima | 500 | 25 | 525 | 4.76 | 8 | 23 |
| 8 | Shuttle | 1,000 | 50 | 1,050 | 4.76 | 9 | 24 |
| 9 | SpamBase | 2,528 | 126 | 2,654 | 4.75 | 57 | 72 |
| 10 | Stamps | 309 | 15 | 324 | 4.63 | 9 | 24 |
| 11 | Waveform | 3,343 | 167 | 3,510 | 4.76 | 21 | 36 |
| 12 | WBC | 213 | 10 | 223 | 4.48 | 9 | 24 |
| 13 | WDBC | 357 | 17 | 374 | 4.55 | 30 | 45 |
| 14 | Wilt | 4,562 | 228 | 4,790 | 4.76 | 5 | 20 |
| 15 | WPBC | 151 | 10 | 161 | 6.21 | 33 | 48 |

**Check a rebuilt ADBench-Advanced.** With the 15 base datasets listed above and `--seed 42`, verify the 180 generated data files against this checksum:

```bash
cd dataset/adbench_adv && LC_ALL=C sh -c 'cat data/*.csv | shasum -a 256'
# b2e04eb173766904d12df0b7837667c2706bd53c2e34c66f21225d0c6d82e091
```

A different hash means the converted base files differ (for example in row order, columns or labels).
