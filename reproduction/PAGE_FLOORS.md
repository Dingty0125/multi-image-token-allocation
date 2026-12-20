# Holding only the page score fixed from below

This diagnostic asks which answer gains on a given response table follow from reaching a particular level of page selection accuracy alone. It uses the same data, action set and weights as the [own-score diagnostic](TRANSFER.md) and the [joint reader check](COMMON.md). Pages are selected independently of who will borrow a choice. The search includes arbitrary randomized policies with perfect hindsight. It need not be possible to construct the policy from observable pixels. Each panel has its own exact, unrounded localization floor P*, set to its recorded long-choice localization score. There are **no constraints on the answer scores**.

For each supplier input and slot use the weighted page credit as the horizontal coordinate of a planar chain. The vertical coordinate is one of the following weighted answer quantities, defined precisely in [the transfer guide](TRANSFER.md).

* C−Z measures the own-question gain over uniform page choice.
* O−Z measures the gain when using a different question in the same gallery.
* J = 2O−C−Z is the margin for retaining half the own-question gain.
* H−M in the controlled experiment measures same-source minus mixed pairing under fair choice of supplier.

The [single-score construction](analysis/transfer_frontier.py) gives sharp lower and upper bounds on each quantity at P = P* and P ≥ P*, and the last attainable P allowing a nonpositive or nonnegative value. A universal positive majority claim requires strictly positive lower bounds on both C−Z and J under the same restriction. An unconditional claim of less than half requires a strictly positive lower bound on C−Z and a strictly negative upper bound on J. At the last nonpositive endpoint itself a strict positive guarantee fails. A positive lower bound on O−Z is weaker than majority retention when the own gain is positive. It does not imply improvement over a good question-independent page preference.

As a separate comparison take the maximum over settings before minimizing. Use the [joint LP](analysis/transfer_lp.py) with only P−P* as the surplus constraint. The code checks the prior answers-plus-page certificates for zero prices on answer constraints. When every removed constraint has price zero, dropping those constraints leaves the old dual lower bound valid and the old assignment feasible. The same optimum thus follows if the prior gap is zero. A lower bound for a maximum guarantees that at least one setting reaches it. Different assignments may attain it in different settings.

Install the [analysis dependencies](requirements-analysis.txt). After all corresponding [reader and selector records](ARRIVALS.md) and [joint certificates](COMMON.md) are present, run a panel as follows.

```sh
python -m analysis.transfer_page double
python -m analysis.transfer_page triple
python -m analysis.transfer_page window
```

Use `--record` with a single-score SHA-256 identifier from the report or with `J` or `H-M` for a corresponding common certificate. In a single-score witness, x is P and y the diagnostic in its original sign. The price is the supporting slope for a lower chain, using the negated objective for an upper limit. The optional `--search` reruns numerical search for the minimax part with the [additional dependencies](requirements-search.txt). All bounds are properties of a fixed sample and of the enumerated reader calls.
