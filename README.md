# How Rounding Error Piles Up in a Carried SSM State

A toy sweep on synthetic data showing how much more output error appears when a rounded SSM state is fed back into later updates than when only a read copy is rounded, across decay rates and bit widths.

Inspired by Liou et al., ReplaySSM: Cache SSM Inputs, Not State (arXiv:2610.13778). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/ssm-state-rounding-reentry-3778/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Random seed | 0 |
| Number of recurrence steps | 3000 |
| Relative error, carried state, 8-bit, decay 0.99 | 0.03764 |
| Relative error, read copy only, 8-bit, decay 0.99 | 0.005374 |
| Error ratio (carried / read), 8-bit, decay 0.99 | 7.003 |
| Error ratio (carried / read), 4-bit, decay 0.99 | 7.627 |
| Reference ratio 1/sqrt(1-a^2), decay 0.99 | 7.089 |
| Error ratio (carried / read), 8-bit, decay 0.9 | 2.293 |
| Error ratio (carried / read), 4-bit, decay 0.9 | 2.209 |
| Reference ratio 1/sqrt(1-a^2), decay 0.9 | 2.294 |
| Largest error ratio over the sweep, 8-bit | 9.84 |
| Largest error ratio over the sweep, 4-bit | 17.91 |

- In this toy run at 8 bits, carrying the rounded state gave more output error than rounding only a read copy at every decay tested, with the ratio rising from 1.67 at alpha 0.800 to 9.84 at alpha 0.995.
- At 8 bits the measured ratio stayed close to the simple independent-error reference 1/sqrt(1-a^2), for example 7.00 against 7.09 at alpha 0.990.
- The read-copy error barely moved with decay, staying between 5.37e-03 and 5.56e-03 at 8 bits and between 9.70e-02 and 1.01e-01 at 4 bits, while the carried error grew as memory got longer.
- At 4 bits and long memory the ratio moved away from the reference, reaching 17.91 at alpha 0.995 against a reference of 10.01. The README notes that round to nearest can stop a small decay from taking effect, which is one possible reason.

## Limits

- All inputs are synthetic Gaussian data the code generates, from one seed (seed 0) and 3000 steps, so the numbers may shift with other seeds.
- The model is a bare scalar-decay recurrence with 4 heads of 32 by 32 state and one simple quantizer, not a trained model or the paper's own setup or data.
- This is a toy illustration of the idea only. It does not test, reproduce or compare against any method or result in the paper.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
