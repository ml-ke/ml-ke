---
title: "Nine Fourths in the Footnotes: Reading the Matrix Multiplication Proof"
date: 2026-12-09 00:00:00 +0300
categories: [Math, AI Engineering]
tags: [complexity theory, matrix multiplication, tensor rank, lower bounds, lean, formal verification]
math: true
image:
  path: /assets/img/cover-nine-fourths-matrix-exponent.webp
  alt: "A matrix grid whose row, column and output wires converge on a tripod hub stamped nine fourths, above a falling exponent axis"
---

## The result was one manuscript out of 736

> **The short version**
> On 24 November 2026 OpenAI posted a 111-page preprint proving that the exponent of square matrix multiplication is exactly $9/4$ over every field, in the model of formal arithmetic circuits. The upper bound had been published eight weeks earlier. The new part is the floor: every circuit for two $n \times n$ matrices needs at least $\lceil n^{9/4}/2 \rceil$ multiplication or division gates, even when linear operations are free. The proof turns on a lower bound nobody ordered, and two complexity theorists found it in the small print. What follows is a reading of what the paper claims, what the repository checks, and what the number does to the field.

Matrix multiplication is the workload that made GPUs a business. Schoolbook multiplication of two $n \times n$ matrices costs $n^3$ scalar operations, and that is what every BLAS kernel you have ever called does, give or take blocking and cache tricks. The interesting question is not how to multiply small matrices quickly but how the cost must grow with $n$, and whether cleverness can push the exponent down to the size of the output, which is $n^2$.

The answer, according to this preprint, is no. The exponent is exactly $9/4$. It is a strange kind of landmark: a proof that a decades-old hope is dead, arrived at by a model that was not trying to kill it, and noticed by humans only after the fact.

## What the paper claims

The abstract is three sentences and worth quoting in full, because most coverage of this result has paraphrased it into something looser:

> We prove that the exponent of square matrix multiplication is 9/4 over every field. The upper bound was known. For each $n \geq 2$, a formal arithmetic circuit multiplying two $n \times n$ matrices needs at least $n^{9/4}/2$ multiplication or division gates.

The model matters more than the number. The paper counts *formal arithmetic circuits*: the inputs are independent variables, the constants lie in the field $F$, the gates add, subtract, multiply and divide by a nonzero rational function, and every output must agree with the corresponding entry of the product as an identity of rational functions. That last clause is what makes the statement valid over finite fields too, where you cannot argue by continuity or by evaluating at random points. It also means the result says nothing about floating-point arithmetic or about bit-level machines. It is a statement about the algebraic complexity of an exact symbolic computation.

The upper half of the claim is not new. OpenAI published an upper bound of $9/4$ over the complex numbers on 2 October 2026, and Amanov, van den Berg and Zuiddam obtained the same bound over every field, building on Lü's separation step for arbitrary characteristic. The 24 November paper supplies the matching lower bound, which is the harder direction and the one that closes the question.

This is also not a one-off. The reference list cites six earlier OpenAI Math Release preprints from September and October 2026, among them *Staggered extraction for exact matrix multiplication over every field* (which put the previous record at $\omega_F < 2.371055$), *Complex Matrix Multiplication Below 2.258 and Rectangular Bounds*, and the 2 October upper bound. The repository that hosts the PDF describes itself as a collection of 736 manuscripts covering 376 result families, and the 9/4 proof was one document in that pile, which is part of why nobody read it closely.

The paper is credited to "OpenAI", with no individual authors named. New Scientist reported that the company did not respond to a request for comment before publication, and that Dan Roberts, a scientist at OpenAI, posted "we knew" on X after the story ran, without elaborating.

## The exponent, and why a floor is different from a ceiling

Write $\omega_F$ for the infimum of the real numbers $s$ for which two $n \times n$ matrices can be multiplied in $O_{F,s}(n^s)$ operations. Schoolbook multiplication gives $\omega \leq 3$. Strassen's seven-product identity, applied recursively to blocks, gives the recurrence

$$T(n) = 7\,T(n/2) + O(n^2),$$

whose solution is $T(n) = \Theta(n^{\log_2 7})$ with $\log_2 7 \approx 2.807$. Every improvement since 1969 has shared work across more entries at once, and every published record until this autumn was an upper bound: a method that achieves a given exponent.

A lower bound is a different object. It says that no method in the model can do better, and it cannot be established by exhibiting an algorithm. The 24 November paper proves that for every $n \geq 2$, any formal arithmetic circuit for the product needs at least $\lceil n^{9/4}/2 \rceil$ multiplication or division gates. Combined with the known upper bound, the exponent is pinned: for every $\varepsilon > 0$ there are circuits of size $O(n^{9/4+\varepsilon})$, and no circuit can go below $n^{9/4}/2$.

That factor $n^{\varepsilon}$ is why "exactly" is asymptotic: at any fixed size you can beat the bound by a constant, and at small sizes by a lot. The table below collects the bounds the paper itself cites, in publication order.

| When | Result | Bound on $\omega$ |
|------|--------|-------------------|
| 1969 | Strassen's seven-product identity, applied to blocks | $\leq \log_2 7 \approx 2.807$ |
| 24 Sep 2026 | Staggered extraction, every field | $< 2.371055$ |
| 24 Sep 2026 | Complex matrices, with rectangular bounds | $< 2.258$ over $\mathbb{C}$ |
| 2 Oct 2026 | Polynomial-multiplication argument, every field | $\leq 9/4$ |
| 24 Nov 2026 | This paper | $= 9/4$ |

The pre-October rows are titles from the paper's reference list; only the 2.371055 figure is quoted in its text.

## The theorem in the small print

The engine of the proof is a problem that has nothing to do with matrices on its face: element distinctness. Given a list of $2^w$ words, each $2^w$ bits long, decide whether any word repeats. Sorting the list and checking adjacent pairs already solves it. A sorting network on $2^w$ records uses $O(2^w w^2)$ comparisons, and comparing or conditionally exchanging two $2^w$-bit words costs $O(w)$ Boolean gates, so the whole test has a small network.

The paper asks how much of that work can be shared when one network must test $t$ independent lists and return the product of their answers, with wiring allowed to cross lists. Theorem 2.2 says the saving is bounded. There is a constant $\sigma > 0$ such that for all sufficiently large $w$ and every $1 \leq t \leq 2^w$, the minimum trivalent tensor-network volume for the batched test exceeds $t \, n_w \, w^{\sigma}$, where $n_w = 2^w \cdot 2^w$ counts the exterior bits. The uniformity in $t$ is the load-bearing part, because the compression argument chooses the replication factor after seeing the network.

Now suppose a matrix multiplication method saved a fixed power of $n$ below $9/4$. Theorem 2.1 converts that saving into a compression of tensor powers: a trivalent network of size $m \leq n^{1.05}$ with $e \geq n$ exterior bits can be replicated into a network of size at most

$$d\left(m\,h^{-\gamma} + e\,h^{\eta}\right),$$

where $h = \lceil \log_2 n \rceil$, $d \leq n^{o(1)}$ is the replication factor, and $\gamma, \eta > 0$ are free parameters. Per copy the first term saves a power of $\log n$; the second charges a small power of $\log n$ for every exterior bit. Choose $\eta$ below the $\sigma$ of Theorem 2.2, apply the compression a fixed number $J$ of times, and the cost per input bit falls below $w^{\sigma}$, which the list test forbids. The contradiction proves $\omega_k \geq 9/4$ over every finite field, and an algebraic argument carries it to every field.

Two details deserve more attention than the headlines gave them. First, the theorem's $\sigma$ is existentially quantified, and the proof in Section 4 establishes the bound for any fixed $0 < \sigma < 1/2$. The first superlinear lower bound for a problem of this kind is therefore superlinear by at most a square-root factor, which is a long way from a tight result. Second, the chain runs through tensor networks whose vertices are three-bit tables, which is why complexity theorists call it a circuit lower bound rather than a tensor bound.

That framing is what made the result famous. Ryan Williams of MIT, who noticed the hidden statement along with Or Zamir of Tel Aviv University, told New Scientist that the problem "was considered essentially a black hole for research since the early 70s". Zamir put the consequence in probabilistic terms: "if the chance was 1 per cent yesterday, maybe it is 5 per cent now", referring to proofs of P versus NP. Neither claim is in the paper. They are expert reactions to a theorem that had been sitting in an appendix.

The geometric core is stated in one paragraph. Assign each tensor a price that is multiplicative under tensor products, additive under direct sums and monotone under linear maps. A rank decomposition with $r$ terms is a single shared label with $r$ possible values, so the ratio of a triangle's perimeter to the shared-label rate bounds the exponent from below. Prices from Euclidean flats give a ratio of two, which is what earlier lower bounds could reach. The critical configuration is a tripod with unit arms: the distance between any two tips is two, the shared-label rate is $8/3$, and the ratio is

$$\frac{6}{8/3} = \frac94.$$

To get $9/4$ you need a geometry in which that tripod cannot occur under the strict-saving hypothesis. Most of the paper's 111 pages are spent proving that it cannot.

## What is checked, and what is not

The repository ships more than a PDF, and this is where a reader should slow down.

There is a Lean formalisation under `lean/`, with a challenge statement in `lean/ComparatorChallenges/MatrixExponent.lean` and a solution module in `lean/OAI/LinearAlgebra/SpectralBooks/ExactExponent.lean`. The challenge file defines a straight-line program whose gates are constants, inputs, addition, subtraction and multiplication, charging one unit per arithmetic gate, and states three theorems: the square exponent is $9/4$, the dual exponent is $1/2$, and the rectangular exponent has a closed form. The accompanying JSON lists the permitted axioms as `propext`, `Quot.sound` and `Classical.choice`, and the comparator README gives the command that checks a solution against a challenge. The solution module proves the three named theorems from imported lemmas rather than restating them.

I did not run the comparator. What I can report from the files is that the formal gate set has no division gate and charges additions and subtractions, while the paper's theorem charges only multiplication and division and leaves linear operations free. Those are different cost models. The comparator checks the solution against the challenge statement; it does not check either against the prose of the preprint. That is a normal division of labour in formalisation, and it is also the exact place where a reader should ask whether the machine-checked statement is the one the abstract advertises.

The one independent piece of mathematics I found is an exposition by Doğan, Lysikov, Sakabe and Walter (arXiv, 6 November 2026), which re-proves the upper bound over every field using a fractional symmetrised tensor value instead of spectral points. It is real work by people outside OpenAI, but it verifies the upper half; the lower bound, which is the new claim, has no such independent treatment yet.

A reader's audit posted on 25 November, which examined the preprint and the repository, found no named expert review and no answer from OpenAI on whether a lower bound holds for word-RAM algorithms. That is one reader's finding on one day, not proof that no review exists, but it is the right standard for a paper posted without an announcement.

## The casualties

Three things die with this paper.

The first is $\omega = 2$. If the exponent were two, matrix multiplication would cost barely more than reading the inputs, and a long line of work on fast algorithms was aimed at getting there. The new lower bound rules it out: no formal arithmetic circuit can multiply below $n^{9/4}/2$, so the gap between the output size and the cost is a fixed quarter power.

The second is Strassen's conjecture on tight tensors, which predicted that a certain class of tensors has asymptotic rank $n^2$. Corollary 1.2 of the paper gives asymptotic rank $n^{9/4}$ for the matrix multiplication tensor, and Section 2.4 draws out the consequence.

The third casualty is a set of hopes about rectangular products. Corollary 1.3 gives a lower bound of $\max\{ab, bc, ca, (abc)^{3/4}\}$ for the geometric border rank of the rectangular tensor $T_{a,b,c}$, and pins the dual exponent $\alpha_F$ between $1/2$ and $2/3$. The $3/4$ power is not arbitrary: three cycled copies of the rectangular tensor multiply to the square tensor, which is exactly where the square bound comes from.

One countervailing detail matters. The new bound is asymptotically stronger than the older quadratic bounds, but those older bounds carry constants that still win at the sizes people use. Bläser proved a rank lower bound of $\frac52 n^2 - 3n$, Landsberg proved $3n^2 - o(n^2)$ over the complex numbers, and Landsberg and Michałek proved a border-rank bound of $2n^2 - \lceil \log_2 n \rceil - 1$. Comparing leading terms only, $n^{9/4}$ overtakes $\frac52 n^2$ at $n = 40$ and $3n^2$ at $n = 82$; the subtractive terms move both crossings a little earlier. At $n = 2$, where the exact rank of the tensor is 7, the new asymptotic bound says only that at least 5 products are needed. Asymptotic strength and practical strength are different currencies, and this paper trades in the first.

## What it changes for anyone who multiplies matrices

Nothing in your BLAS call. OpenBLAS, MKL and cuBLAS multiply in $n^3$ with blocked kernels tuned to the cache hierarchy; the exponent is irrelevant at the sizes a model or a simulation uses. Strassen's algorithm is implemented in a few libraries, wins only for large matrices with favourable memory behaviour, and loses badly when it does not. A lower bound of $9/4$ does not make any existing kernel slower.

What it does change is the research agenda: the $n^2$ dream is over, rectangular products have a sharper constraint, and the lower-bound technique, which turns a hypothetical fast product into a compression of tensor networks and then into a violation of a counting bound, is a template other algebraic problems can borrow.

| Claim | What it changes | What it does not change |
|-------|-----------------|-------------------------|
| $\omega = 9/4$ over every field | The target for fast-algorithm research | Any shipped BLAS kernel or its constants |
| First superlinear circuit lower bound | What complexity theorists think is provable | Whether P equals NP |
| Strassen's tight-tensor conjecture is false | How tensor rank is taught | Strassen's algorithm as a practical method |
| Rectangular bound with the $(abc)^{3/4}$ term | Contraction-order reasoning for tensor networks | Library support for batched matrix products |
| Lean challenge and solution in the repo | How such claims can be checked | Whether the formal cost model matches the paper |

The last row is the one to keep. For anyone outside algebraic complexity, the formal artefacts are the most useful part of the release: they show how to state a claim precisely enough for a machine to answer. The paper's prose and the Lean statement are not yet the same object, and closing that gap is far cheaper than proving the theorem.

## How to read the next one

A run of AI-produced mathematics releases will keep arriving, and most will be described in press coverage one paragraph removed from the abstract. Six checks separate a result from a headline.

- **Name the model of computation.** Formal arithmetic circuits, word RAM, floating point and Boolean circuits are different worlds; an exponent true in one can be false in another.
- **Separate upper from lower bound.** An upper bound is an algorithm; a lower bound says no such algorithm exists. Different failure modes, different review standards.
- **Check whether "exactly" is asymptotic.** Look for the $\varepsilon$ and for the smallest $n$ at which the bound is stated.
- **Read the formal artefact, not the announcement.** Which gates, cost function, axioms and theorem names does the machine check?
- **Ask who reviewed it.** A paper posted without an announcement and noticed afterwards has not been refereed, whatever its length.
- **Ask who wrote it.** A corporate author, no named humans and an unreleased model is a different object from authors who answer email.

## The arithmetic, run

Two small programs make the numbers in this post checkable. The first implements Strassen's recursion over the integers, so the comparison with schoolbook multiplication is exact rather than approximate, and then prints the multiplication counts that produce the exponent.

{% raw %}
```python
import math
import random


def schoolbook(A, B):
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            a = A[i][k]
            if a:
                for j in range(n):
                    C[i][j] += a * B[k][j]
    return C


def add(X, Y, sign=1):
    return [[x + sign * y for x, y in zip(rx, ry)] for rx, ry in zip(X, Y)]


def strassen(A, B):
    n = len(A)
    if n == 1:
        return [[A[0][0] * B[0][0]]]
    h = n // 2
    a, b = [r[:h] for r in A[:h]], [r[h:] for r in A[:h]]
    c, d = [r[:h] for r in A[h:]], [r[h:] for r in A[h:]]
    e, f = [r[:h] for r in B[:h]], [r[h:] for r in B[:h]]
    g, k = [r[:h] for r in B[h:]], [r[h:] for r in B[h:]]
    m1 = strassen(add(a, d), add(e, k))
    m2 = strassen(add(c, d), e)
    m3 = strassen(a, add(f, k, -1))
    m4 = strassen(d, add(g, e, -1))
    m5 = strassen(add(a, b), k)
    m6 = strassen(add(c, a, -1), add(e, f))
    m7 = strassen(add(b, d, -1), add(g, k))
    c11 = add(add(m1, m4), add(m7, m5, -1))
    c12 = add(m3, m5)
    c21 = add(m2, m4)
    c22 = add(add(add(m1, m3), m6), m2, -1)
    return [c11[i] + c12[i] for i in range(h)] + [c21[i] + c22[i] for i in range(h)]


random.seed(7)
matches = []
for n in (2, 4, 8, 16, 32):
    A = [[random.randint(-9, 9) for _ in range(n)] for _ in range(n)]
    B = [[random.randint(-9, 9) for _ in range(n)] for _ in range(n)]
    matches.append(strassen(A, B) == schoolbook(A, B))
print("exact integer match at n=2,4,8,16,32:", matches)

print("depth  Strassen(7^d)  schoolbook(8^d)  ratio")
for d in range(1, 13):
    print(f"{d:>5}  {7**d:>14}  {8**d:>15}  {(7/8)**d:>6.3f}")

print("Strassen exponent log2(7) =", round(math.log2(7), 6))
print("new exponent 9/4 =", 9 / 4, "| previous published", 2.371055)
for n in (10**3, 10**6, 10**9):
    print(f"n=10^{round(math.log10(n))}: n^2.371055 / n^2.25 = {n**2.371055 / n**2.25:.3g}")

for c, name in ((2.5, "2.5*n^2"), (3.0, "3*n^2")):
    n = 2
    while n**2.25 <= c * n**2:
        n += 1
    print(f"n^(9/4) overtakes {name} at n = {n}")
```
{% endraw %}

```text
exact integer match at n=2,4,8,16,32: [True, True, True, True, True]
depth  Strassen(7^d)  schoolbook(8^d)  ratio
    1               7                8   0.875
    2              49               64   0.766
    3             343              512   0.670
    4            2401             4096   0.586
    5           16807            32768   0.513
    6          117649           262144   0.449
    7          823543          2097152   0.393
    8         5764801         16777216   0.344
    9        40353607        134217728   0.301
   10       282475249       1073741824   0.263
   11      1977326743       8589934592   0.230
   12     13841287201      68719476736   0.201
Strassen exponent log2(7) = 2.807355
new exponent 9/4 = 2.25 | previous published 2.371055
n=10^3: n^2.371055 / n^2.25 = 2.31
n=10^6: n^2.371055 / n^2.25 = 5.33
n=10^9: n^2.371055 / n^2.25 = 12.3
n^(9/4) overtakes 2.5*n^2 at n = 40
n^(9/4) overtakes 3*n^2 at n = 82
```

Two things to take from that output. The exact match confirms the recursion is Strassen's and not a near miss: integer arithmetic leaves nowhere for a wrong formula to hide. The count table shows why the exponent is $\log_2 7$ rather than a hand-waved "about 2.8": at recursion depth $d$ the method performs $7^d$ scalar multiplications and schoolbook performs $8^d$, and the ratio is $(7/8)^d$. The gap widens forever but starts small, which is the constant-factor problem that keeps Strassen out of most libraries.

The second program checks the paper's two headline constants: the tripod ratio and the exponent at small sizes.

{% raw %}
```python
from fractions import Fraction as F
from math import ceil

# The tripod that sets the constant: three unit arms, tip distances 2,
# shared-label rate 8/3, so the ratio is 6/(8/3).
tripod = F(6, 1) / F(8, 3)
print("tripod ratio 6/(8/3) =", tripod, "| equals 9/4:", tripod == F(9, 4))

# Corollary 1.2: an exact bilinear algorithm at side n needs ceil(n^(9/4)) products.
for n in (2, 4, 64):
    print(f"n={n:>2}: ceil(n^2.25) = {ceil(n ** 2.25):>7}")

# Corollary 1.3: rectangular lower bound max{ab, bc, ca, (abc)^(3/4)}.
# At a=b=c=n the 3/4 term beats n^2, which is where the square bound comes from.
for n in (16, 81, 256):
    abc = n ** 3
    print(f"n={n:>3}: (abc)^(3/4) = {int(abc ** 0.75):>10} | n^2 = {n * n:>6} | ratio = {abc ** 0.75 / (n * n):.1f}")
```
{% endraw %}

```text
tripod ratio 6/(8/3) = 9/4 | equals 9/4: True
n= 2: ceil(n^2.25) =       5
n= 4: ceil(n^2.25) =      23
n=64: ceil(n^2.25) =   11586
n= 16: (abc)^(3/4) =        512 | n^2 =    256 | ratio = 2.0
n= 81: (abc)^(3/4) =      19683 | n^2 =   6561 | ratio = 3.0
n=256: (abc)^(3/4) =     262144 | n^2 =  65536 | ratio = 4.0
```

The $n = 2$ line is the useful reality check. The lower bound says an exact bilinear algorithm for $2 \times 2$ matrices needs at least 5 products; the exact rank of that tensor is 7. A bound that is asymptotically tight can be loose by 40 percent at the smallest size, and neither fact contradicts the other. The rectangular rows show the $(abc)^{3/4}$ term dominating $n^2$ by a factor that grows as $n^{1/4}$, the same quarter power in a different costume.

## Key takeaways

| Point | Detail |
|-------|--------|
| The claim | $\omega_F = 9/4$ over every field, in formal arithmetic circuits; at least $\lceil n^{9/4}/2 \rceil$ multiplication or division gates per circuit |
| What is new | The lower bound. The $9/4$ upper bound was published on 2 October 2026 |
| The mechanism | A strict saving below $9/4$ would compress tensor powers enough to break a lower bound on testing many independent lists for duplicates |
| What is checked | An independent exposition of the upper bound; a Lean challenge and solution in the repository; no formal link yet between the Lean cost model and the paper's prose |
| What it kills | $\omega = 2$, Strassen's tight-tensor conjecture, and any expectation of near-quadratic exact matrix multiplication |
| What it does not touch | Your BLAS kernel, floating-point performance, or the constants that decide which algorithm a library ships |

## References

- OpenAI, *The matrix multiplication exponent is nine fourths*, 24 November 2026 — [preprint PDF](https://raw.githubusercontent.com/openai/math/main/preprints/The-matrix-multiplication-exponent-is-nine-fourths-November-24-2026/paper.pdf)
- Matthew Sparkes, *OpenAI solved a huge problem in computer science and didn't say anything*, New Scientist, 4 December 2026 — [newscientist.com](https://www.newscientist.com/article/2602472-openai-solved-a-huge-problem-in-computer-science-and-didnt-even-notice/)
- M. L. Doğan, V. Lysikov, K. Sakabe, M. Walter, *Tensor value and the 9/4 bound for matrix multiplication*, arXiv:2611.09716, 6 November 2026 — [arxiv.org/abs/2611.09716](https://arxiv.org/abs/2611.09716)
- OpenAI, *Mathematics manuscript collection* (736 manuscripts, 376 result families) — [CONTENTS.md](https://github.com/openai/math/blob/main/CONTENTS.md)
- OpenAI, Lean formalisation of the matrix exponent results — [ComparatorChallenges/MatrixExponent.lean](https://github.com/openai/math/blob/main/lean/ComparatorChallenges/MatrixExponent.lean) and [ExactExponent.lean](https://github.com/openai/math/blob/main/lean/OAI/LinearAlgebra/SpectralBooks/ExactExponent.lean)
- Reader's audit of the preprint and repository, 25 November 2026 — [dev.to](https://dev.to/axrisi/openais-claim-that-the-matrix-multiplication-exponent-is-exactly-94-and-what-has-been-checked-398j)

## Related posts

- [The padding tax: what batch shape costs before the GPU starts](/posts/padding-tax-batch-shape/) — the arithmetic of matrix shapes in serving, where the exponent never matters but the constants do
- [CellGemma under the residual screen](/posts/cellgemma-residual-perturbation-screen/) — another audit of a paper's claims against what its own artefacts show
- [Weak supervision, audited by its own labelling functions](/posts/weak-supervision-labeling-function-audit/) — the same habit of checking a headline against the file
- [GPU optimization from first principles](/posts/gpu-optimization/) — why the $n^3$ kernel is still the one your library ships
