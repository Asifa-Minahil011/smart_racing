# Experiments 4 and 5
## Measurement environment

Windows 11 build 26200, AMD64, Intel Family 6 Model 154 Stepping 4, 12 logical processors and CPython 3.12.14. Each cell had two warm-ups and seven measured repetitions using perf_counter. Each algorithm received the same records within a cell. The timing window excludes input generation, verification, rendering and file output. The garbage collector is disabled only during each measurement. Raw repeats, mean, median and sample standard deviation are stored in experiments/results.

## Experiment 4 · Event priority queue

Objective. Measure enqueue and extraction separately while verifying strict event order, cancellation and expiry.

Procedure. For n in 100, 1,000 and 10,000, generate n events with seed 4724 + n, n/10 timestamp buckets and six priorities. In a separate untimed verification run, compare returned tuples against a sorted reference after removing the cancelled records. Cancel every tenth event by sequence. Insertion includes record allocation and heap pushes. Extraction includes skipped records and construction of the output keys. Empty-queue construction and marking cancellations are untimed. Physical pops count cancelled entries as well as live entries.

| Events | Cancelled | Returned | Pushes | Pops | Insert ms | Extract ms |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 10 | 90 | 100 | 100 | 0.104 | 0.092 |
| 1000 | 100 | 900 | 1000 | 1000 | 1.113 | 1.089 |
| 10000 | 1000 | 9000 | 10000 | 10000 | 13.427 | 20.001 |

The expiry fixture cancelled an oil event before firing, then activated two overlapping oil effects and one speed restriction. Observed oil penalty / speed cap by simulated second were t=0: 3/none; t=1: 3/0.5; t=2: 2/0.5; t=3: 2/none; t=4: 0.0/none. The reference matched at every timestamp. The 10,000-event dataset had 5101 records beyond the first in their identical timestamp/priority groups, so sequence was exercised directly.

Interpretation. Push and physical-pop counts tracked n exactly. At the largest size, draining was slower than insertion because it traversed the full heap and materialized results. The theoretical worst-case cost for n pushes or n physical extractions is O(n log n). The dataset has a fixed 10% cancellation rate and represents queue calls, with graph mutations and route searches outside the timed region. Timing variation and one host limit generalization. The tested queue ordered all live events and retained overlap semantics in the untimed fixture.

## Experiment 5 · Sorting and top-k

Objective. Compare the three full standings sorts and a size-k heap using the championship comparator.

Procedure. Generate n in 100, 1,000 and 10,000 with seed 5245 + n. Reuse the arbitrary records in random, sorted and reverse-sorted order. The duplicate-heavy fixture has two points groups, tied sporting statistics within a group, and unique IDs as final tie-breakers. For each shape compare Merge, Quick and Heap Sort, then top-k at k = 5 and k = 90% of n. Verification uses Python sorted with the same total key in a separate run. Count comparator evaluations in another untimed pass. Timing includes working-copy/wrapper initialization and ordered result construction.

Random-input scaling. Time is in milliseconds.

| n | Method | k | Mean ms | Median ms | SD ms | Comparisons |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | merge | 100 | 0.289 | 0.272 | 0.029 | 545 |
| 100 | quick | 100 | 0.383 | 0.382 | 0.003 | 1198 |
| 100 | heap | 100 | 0.445 | 0.441 | 0.014 | 1048 |
| 100 | top-k | 5 | 0.095 | 0.094 | 0.003 | 157 |
| 100 | top-k | 90 | 0.358 | 0.244 | 0.174 | 751 |
| 1000 | merge | 1000 | 5.536 | 5.938 | 1.410 | 8720 |
| 1000 | quick | 1000 | 6.919 | 6.322 | 1.164 | 18228 |
| 1000 | heap | 1000 | 8.145 | 8.212 | 1.001 | 16829 |
| 1000 | top-k | 5 | 0.773 | 0.745 | 0.068 | 1096 |
| 1000 | top-k | 900 | 4.112 | 3.548 | 0.786 | 10785 |
| 10000 | merge | 10000 | 69.368 | 69.389 | 6.600 | 120468 |
| 10000 | quick | 10000 | 113.051 | 111.604 | 7.572 | 240033 |
| 10000 | heap | 10000 | 140.871 | 137.437 | 11.605 | 235549 |
| 10000 | top-k | 5 | 7.324 | 7.210 | 0.285 | 10121 |
| 10000 | top-k | 9000 | 60.082 | 54.532 | 9.094 | 141820 |

All input shapes at n = 10,000. Cells show mean milliseconds.

| Input shape | Merge | Quick | Heap | Top 5 | Top 9,000 |
| --- | --- | --- | --- | --- | --- |
| random | 69.368 | 113.051 | 140.871 | 7.324 | 60.082 |
| sorted | 44.919 | 88.044 | 135.309 | 9.738 | 69.006 |
| reverse | 98.071 | 92.474 | 126.544 | 19.729 | 53.832 |
| duplicate-heavy | 65.272 | 93.053 | 159.347 | 8.892 | 60.270 |

Interpretation. At 10,000 records, top five beat Merge Sort in 4 of four input shapes. At k = 9,000 the heap was slower than Merge Sort in 1 of four shapes. A larger k adds heap maintenance and ordered extraction. Input order affects replacement frequency: reverse-ranked input gives each later record a chance to replace a current winner. Sorting counters also vary by input order, especially the merge comparisons on already ordered input. The asymptotic bounds in the design section and these measured timings describe different properties. One interpreter, one seeded input per cell, and a ten-racer gameplay limit mean these large datasets illustrate scaling and cannot predict every real race. All full rankings and top-k prefixes matched their reference.
