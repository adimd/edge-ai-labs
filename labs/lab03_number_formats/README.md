# Lab 3: How numbers are stored

**Block A, Foundations** · Laptop only · About 2 hours · Prepares for Labs 10 to 12

## Aim

See, bit by bit, how float32, float16, bfloat16, fixed point and int8 store a number, and what each costs in memory and error.

**Hand in:** the results table, the figure `results/format_errors.png`, answers to the viva questions, and the exit ticket.

## Theory

A **float32** has 1 sign bit, 8 exponent bits and 23 mantissa bits: value = (−1)^sign × 1.mantissa × 2^(exponent − 127). It covers about 10^−38 to 10^38 with about 7 significant digits.

| Format | Bits | Range | Precision | Used for |
| --- | --- | --- | --- | --- |
| float32 | 32 | ±3.4 × 10^38 | about 7 digits | Training, reference |
| float16 | 16 (5 exponent, 10 mantissa) | ±65,504 | about 3 digits | GPUs, some NPUs |
| bfloat16 | 16 (8 exponent, 7 mantissa) | same as float32 | about 2 to 3 digits | Training accelerators |
| Qm.n fixed point | 8, 16 or 32 | set by m | step 2^−n | DSP code, old MCUs |
| int8 with a scale | 8 | set by the scale | scale / 2 | Edge inference |

**Fixed point Qm.n** puts n bits after the binary point. In 8 bits, Q0.7 has a step of 1/128 and a range of −1 to 0.992.

**Sums need more bits than the numbers.** One int8 × int8 product can be as large as 128 × 128 = 16,384. Adding 64 of them can reach 1,048,576, far past int16's 32,767. That is why int8 inference keeps sums (accumulators) in int32.

**Worked example.** Store 0.3 in Q3.4: step = 1/16 = 0.0625, 0.3 / 0.0625 = 4.8, round to 5, stored value 5 × 0.0625 = 0.3125, error 0.0125 (less than half a step, 0.03125).

## Procedure

1. From the repo root run `python labs/lab03_number_formats/lab03.py`. Read each printed section before moving on.
2. Section 1: write 0.75 and −6.5 as sign, exponent and mantissa by hand. Then add them to the list in the script and check.
3. Section 3: add Q1.6 and Q2.5. Which Q format would you choose for weights between −1.5 and 1.5?
4. Section 4: change the number of products from 64 to 2,000. Does int32 still hold the sum?
5. Section 5: which format gives the smallest error at 1 byte per weight, and why does Q0.7 do worse than int8 with a scale?

## Results

| Format | Bytes for all weights | Largest error | Mean error |
| --- | --- | --- | --- |
| float32 | | | |
| float16 | | | |
| bfloat16 | | | |
| Q0.7 | | | |
| int8 with a scale | | | |

**What you should see:** float16 errors around 10^−4, bfloat16 around 10^−3, both 8-bit formats around 10^−2 at a quarter of the size. The int16 sum of 64 products wraps around to a wrong, even negative, number.

## Viva questions

1. Why can 0.1 not be stored exactly in float32?
2. bfloat16 and float16 are both 16 bits. When would you choose each?
3. Why is int8 with a scale better than Q0.7 for these weights?
4. How many int8 × int8 products can an int32 sum hold in the worst case?

## Exit ticket

A layer has 637 inputs. Can its int8 sum overflow an int16? Show the worst case.
