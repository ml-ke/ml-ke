---
title: "Half a Percent of the Headline: What Mandrake's TerraBase Actually Ships"
date: 2026-12-12 00:00:00 +0300
categories: [Data Science, Machine Learning]
tags: [open data, protein engineering, dataset audit, Hugging Face, licensing, India, bioinformatics]
image:
  path: /assets/img/cover-terrabase-protein-catalogues.webp
  alt: "A DNA ribbon feeding four labelled trays of protein sequences, with one tray lifted out under a CC BY 4.0 seal and a much larger sealed stack left behind"
---

> **What shipped, in one line**
> On 10 December 2026, Mandrake Bio, a Bengaluru biomolecular design company, put four protein-family catalogues from its TerraBase database on Hugging Face under **CC BY 4.0**: Cas9, recombinases, reverse transcriptases and cytochrome P450s. About 5.45 million protein sequences, 1.47 GB compressed, with a methods page and a benchmark page inside every family folder.
{: .prompt-info }

Open biological data is usually announced as a scale figure and then handed over as a download link with no documentation. This release is the other shape. The interesting part is not the trillion-base headline; it is that each of the four folders carries a `BENCHMARKS.md` that names the published collection it was compared against, re-runs both sides under one set of clustering parameters, and then prints the thresholds where the new catalogue **loses**. For anyone who trains on protein sequence, that page is worth more than the extra rows.

So this post reads the artifact rather than the press coverage. I downloaded two of the four files, parsed them, and checked every count the dataset card publishes. Where I quote a cluster number, it comes from Mandrake's own benchmark page and I say so, because re-running MMseqs2 clustering was not part of this check.

## What actually shipped

Four family folders, 24 files in total, one compressed JSONL per family plus a README, METHODS, BENCHMARKS and a five-record example. The JSONL format is one protein per line: an identifier, a summary block with length and motif calls, a metadata block naming the source database and genome, and the sequence itself.

| Catalogue | Proteins | Clusters at 90% | Clusters at 30% | Compressed size |
|---|---:|---:|---:|---:|
| Cytochrome P450 | 3,052,712 | 1,050,431 | 46,206 | 953.7 MB |
| Recombinase, tyrosine | 1,675,181 | 641,736 | 39,901 | 311.4 MB (both recombinase families) |
| Recombinase, large serine | 283,214 | 88,338 | 3,365 | — |
| Cas9 | 227,539 | 38,366 | 1,935 | 145.9 MB |
| Reverse transcriptase | 211,820 | 90,750 | 9,565 | 55.6 MB |

The cluster columns are Mandrake's, and the P450 ladder is computed over the 2,414,704 records that carry the heme-binding motif rather than all 3,052,712. The two recombinase families share one file. Nothing in the release is a model; it is sequence, annotation and provenance.

The company's framing is that public protein databases "were built to catalogue what biology has already described," and that tracing each protein back to the DNA that encodes it, plus the genomic neighbourhood around it, is the difference. That is a claim about data construction, not about accuracy, and it is testable in one specific way: whether the sequences are new. The benchmark pages answer that per family.

## Half a percent of the headline

The press coverage leads with 15.83 trillion DNA bases and 1.10 billion protein representative records. Both figures are in the company's own materials. The released catalogues are a much smaller number, and the arithmetic is worth doing before you plan a training run around it.

```python
import json, urllib.request

TREE = ("https://huggingface.co/api/datasets/BioMandrake/Mandrake-Terrabase"
        "/tree/main?recursive=true")
HEADLINE = 1_102_877_376          # representatives, company blog, 100% identity
BYTES = {e["path"].split("/")[0]: e["size"]
         for e in json.load(urllib.request.urlopen(TREE))
         if e["path"].endswith(".jsonl.gz")}

# records, clustering denominator, 30%-identity clusters: as published per catalog
FAMILIES = {
    "Cas9":                      (227_539, 227_539, 1_935),
    "Reverse transcriptase":     (211_820, 211_820, 9_565),
    "Recombinase, tyrosine":   (1_675_181, 1_675_181, 39_901),
    "Recombinase, large serine": (283_214, 283_214, 3_365),
    "Cytochrome P450":         (3_052_712, 2_414_704, 46_206),
}
released = sum(r for r, d, c in FAMILIES.values())
disk = sum(BYTES.values())

print(f"released proteins          {released:,}")
print(f"headline representatives   {HEADLINE:,}")
print(f"released share             {100 * released / HEADLINE:.3f}%")
print(f"compressed on disk         {disk / 1e9:.3f} GB")
print(f"bytes per record           {disk / released:.1f}")
print(f"full set at that rate      {HEADLINE * disk / released / 1e9:.1f} GB")
print()
print(f"{'family':32s} {'proteins':>10} {'30% clusters':>13} {'per lineage':>12}")
for name, (r, d, c) in FAMILIES.items():
    print(f"{name:32s} {r:>10,} {c:>13,} {d / c:>12.1f}")
print()
p450 = FAMILIES["Cytochrome P450"][0]
print(f"two recombinase families         {1_675_181 + 283_214:,}")
print(f"P450 share of released proteins  {100 * p450 / released:.1f}%")
print(f"P450 motif-intact share          {100 * 2_414_704 / p450:.1f}%")
```

```text
released proteins          5,450,466
headline representatives   1,102,877,376
released share             0.494%
compressed on disk         1.467 GB
bytes per record           269.1
full set at that rate      296.8 GB

family                             proteins  30% clusters  per lineage
Cas9                                227,539         1,935        117.6
Reverse transcriptase               211,820         9,565         22.1
Recombinase, tyrosine             1,675,181        39,901         42.0
Recombinase, large serine           283,214         3,365         84.2
Cytochrome P450                   3,052,712        46,206         52.3

two recombinase families         1,958,395
P450 share of released proteins  56.0%
P450 motif-intact share          79.1%
```

Five and a half million proteins is 0.494% of the headline, and at the measured 269 bytes per compressed record the whole 1.10 billion would be roughly 297 GB. The company says the rest of TerraBase stays with it, built with proprietary methods, and that the methods will be published.

That gap is not a scandal. A family catalogue is what an engineering team can use; a general protein corpus is what a foundation model needs, and the four families released here are the ones people actually edit and engineer with. The practical point is narrower: if you cite this release, cite 5.45 million, not 1.10 billion, and do not assume the files contain the sequence space the blog post describes.

## Rows are not lineages

The second thing the release makes measurable is duplication. A row count tells you how many sequences were found; the same sequence in forty near-identical genomes is forty rows and one lineage. Mandrake clusters every family at fixed identity thresholds with the same parameters, which lets you compute what a row actually buys.

| Family | Proteins | Clusters at 30% identity | Proteins per lineage |
|---|---:|---:|---:|
| Cas9 | 227,539 | 1,935 | 117.6 |
| Recombinase, large serine | 283,214 | 3,365 | 84.2 |
| Cytochrome P450 | 2,414,704 | 46,206 | 52.3 |
| Recombinase, tyrosine | 1,675,181 | 39,901 | 42.0 |
| Reverse transcriptase | 211,820 | 9,565 | 22.1 |

At the loosest threshold the five ladders hold 100,972 distinct lineages across the 4.81 million records that enter them, 47.7 rows per lineage. The spread between families is more than fivefold, and it runs the opposite way to the row counts: reverse transcriptase has the fewest rows and the best row-to-lineage ratio, while Cas9 has one of the largest rows-per-lineage ratios in the release. A random 90/10 split on a concatenated file would put near-identical Cas9 variants on both sides of the split almost every time. That is not a defect in the data; it is a reason to split on cluster, not on row, and the ladder gives you the thresholds to do it with.

The Cas9 comparison against the published collection is the cleanest one in the release, because it is done like-for-like:

| Identity | This catalogue, ≥800 aa | CRISPR-Cas Atlas, ≥800 aa | Ratio |
|---|---:|---:|---:|
| Sequences | 226,873 | 86,629 | 2.62× |
| 90% clusters | 38,092 | 21,662 | 1.76× |
| 70% clusters | 19,824 | 11,484 | 1.73× |
| 50% clusters | 6,623 | 3,282 | 2.02× |
| 30% clusters | 1,883 | 350 | 5.38× |

The Atlas numbers are measured, not quoted: the benchmark page says the 5.27 GB v1.0 release was downloaded, every gene annotated Cas9 extracted, then deduplicated and clustered under TerraBase's parameters. That is the right way to run a comparison and it is rare to see it spelled out.

## Where the card says it loses

The viral reverse transcriptase panel is the one to read if you are deciding whether to trust the rest of the page. Zheng et al. (2025) surveyed viral RTs from IMG/VR, and when both sets are clustered under one parameter set the ordering reverses by threshold.

| Identity | This catalogue, viral only | Zheng 2025 | Ratio |
|---|---:|---:|---:|
| 90% | 4,925 | 6,905 | 0.71× |
| 85% | 4,410 | 6,042 | 0.73× |
| 70% | 3,064 | 3,131 | 0.98× |
| 30% | 431 | 95 | 4.54× |

Mandrake's own reading is that many of its viral RTs are near-identical variants from related phages, so they collapse 5.2-fold between 100% and 90% identity, while Zheng's spread more evenly and yields more clusters at 85-90%. Below 70% the order flips. The page prints 0.71× on its own product and explains why.

Two other comparisons carry the same kind of qualification, and the page states both. Against proMGE (2022), the recombinase totals are not comparable at all: proMGE censuses five recombinase families to TerraBase's two, and a large share of its 2.8 million are the DDE transposases this release excludes by design, so the page refuses the row-by-row subtraction and compares only the two families both cover, using sequences it re-derived from representative genomes. Against Durrant et al. (2023), the attachment-site column reads "not in this release": their 6,207 large serine recombinases come with a recovered attachment site, and this catalogue does not carry one.

That is the pattern to look for in any dataset card. A benchmark that only reports wins is a marketing page. This one reports a 0.71× and a missing column, which is why the rest of its numbers merit attention.

## Annotations that are not gates

The Cas9 methods page contains the sentence I would put on the front of the release: length and the RuvC-I motif are **annotations, never selection gates**. A reader who filters on the annotation and treats it as a quality score changes the dataset in ways the card warns about. The effect is measurable.

```python
import gzip, json, os, collections, urllib.request

URL = ("https://huggingface.co/datasets/BioMandrake/Mandrake-Terrabase"
       "/resolve/main/Cas9-TerraBase/Cas9_TerraBase.jsonl.gz")
path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "Cas9_TerraBase.jsonl.gz")
if not os.path.exists(path):
    urllib.request.urlretrieve(URL, path)

rows = [json.loads(line) for line in gzip.open(path, "rt")]
n = len(rows)
has = [r["summary"]["length"] for r in rows if r["summary"].get("ruvc_motif_present")]
hasnt = [r["summary"]["length"] for r in rows if not r["summary"].get("ruvc_motif_present")]
has.sort()
hasnt.sort()
variants = collections.Counter(r["summary"].get("ruvc_motif") for r in rows
                               if r["summary"].get("ruvc_motif_present"))
two = sum(v for k, v in variants.items() if k in ("GLDIG", "GLDLG"))

def band(xs):
    return f"p10 {xs[len(xs) // 10]}  p90 {xs[int(len(xs) * 0.9)]}"

print(f"records                  {n:,}")
print(f"distinct sequences       {len(set(r['protein'] for r in rows)):,}")
print(f"RuvC-I motif present     {len(has):,} ({100 * len(has) / n:.2f}%)")
print(f"GLDIG + GLDLG of calls   {100 * two / len(has):.1f}%")
print(f"motif present n={len(has):,}   {band(has)}")
print(f"motif absent  n={len(hasnt):,}   {band(hasnt)}")
print(f"tier Q                   {sum(1 for r in rows if r['summary']['tier'] == 'Q'):,}")
with_domain = sum(1 for r in rows if r["metadata"].get("domain"))
print(f"metadata.domain present  {with_domain:,} ({100 * with_domain / n:.1f}%)")
```

```text
records                  227,539
distinct sequences       227,539
RuvC-I motif present     132,906 (58.41%)
GLDIG + GLDLG of calls   77.4%
motif present n=132,906   p10 1047  p90 1483
motif absent  n=94,633   p10 874  p90 1714
tier Q                   132,677
metadata.domain present  31,886 (14.0%)
```

Three things come out of that table.

A motif filter throws away 41.6% of the catalogue, and the records it throws away are not a random sample: without the motif, the 10th percentile drops from 1,047 to 874 residues and the 90th rises from 1,483 to 1,714. The motif-absent half is both shorter and longer than the motif-present half, which is what you would expect if it contains divergent or partial homologs rather than junk. Filtering on it would remove exactly the sequence space the release was built to add.

A motif *annotation* is also nearly reducible to two variants. GLDIG and GLDLG account for 77.4% of the calls, so a "motif matches" feature is close to a binary flag for two well-known families and carries little information about the other 22.6%.

The metadata is not uniform across the four files. In the Cas9 catalogue the `domain` field is present for 31,886 records (14.0%), because the ENA-side metagenome records do not carry it, while the reverse transcriptase catalogue fills the field for every one of its 211,820. A sampling scheme that weights by domain, or a stratified split on it, works in one catalogue and silently drops records in the other.

## What a loader sees

The same exercise on the reverse transcriptase catalogue checks the rest of the card against the file.

```python
import gzip, json, os, statistics, collections, urllib.request

URL = ("https://huggingface.co/datasets/BioMandrake/Mandrake-Terrabase"
       "/resolve/main/Reverse_Transcriptase-TerraBase/RT_TerraBase.jsonl.gz")
path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "RT_TerraBase.jsonl.gz")
if not os.path.exists(path):
    urllib.request.urlretrieve(URL, path)

rows = [json.loads(line) for line in gzip.open(path, "rt")]
lengths = sorted(r["summary"]["length"] for r in rows)
n = len(rows)
motif = sum(1 for r in rows if r["summary"].get("motif_c_present"))

print(f"records                  {n:,}")
print(f"distinct sequences       {len(set(r['protein'] for r in rows)):,}")
print(f"length mean / median     {sum(lengths) / n:.1f} / {statistics.median(lengths):.0f}")
print(f"10th-90th percentile     {lengths[n // 10]}-{lengths[int(n * 0.9)]}")
print(f"motif C intact           {motif:,} ({100 * motif / n:.1f}%)")
print(f">=800 aa                 {sum(1 for x in lengths if x >= 800):,} ({100 * sum(1 for x in lengths if x >= 800) / n:.1f}%)")
tiers = collections.Counter(r["summary"]["tier"] for r in rows)
print(f"tier Q / tier B          {tiers['Q']:,} / {tiers['B']:,}")
dom = collections.Counter(r["metadata"].get("domain") for r in rows)
print("domain " + " | ".join(f"{k or 'missing'} {v:,}" for k, v in dom.most_common()))
src = collections.Counter(r["metadata"].get("source_db") for r in rows)
print("top sources " + " | ".join(f"{k} {v:,}" for k, v in src.most_common(3)))
print(f"bytes per record (gz)    {os.path.getsize(path) / n:.1f}")
```

```text
records                  211,820
distinct sequences       211,820
length mean / median     462.0 / 431
10th-90th percentile     261-636
motif C intact           182,743 (86.3%)
>=800 aa                 12,370 (5.8%)
tier Q / tier B          178,541 / 33,279
domain bacteria 184,353 | Virus 25,758 | archaea 1,454 | Provirus 255
top sources BV-BRC_Bac 80,739 | NCBI_Bac 48,600 | MGnify_Bac 33,359
bytes per record (gz)    262.6
```

Every figure on the card reproduces: 211,820 records, all distinct sequences, 86.3% carrying the intact motif C, a mean length of 462 against a published 462.0. The Cas9 file reproduces its stated 227,539 sequences, mean 1,255.5, median 1,220, 947-1,500 for the 10th-90th percentile, and 226,873 records at or above 800 residues. Across both files, nothing drifted.

Two details a loader should plan for. The reverse transcriptase file has a minimum length of 36 residues and a maximum of 12,719, so a fixed-width encoder needs a clipping decision before it sees the 10th percentile. And the tier field is not a quality score you can sort on: tier Q means the motif is present and the length threshold is met, which drops 33,279 records here and 94,862 in Cas9. Tier B is not the set of bad sequences; it is the set that failed an annotation check.

## Five checks before you train

1. **Read the licence of both sides.** TerraBase catalogues are CC BY 4.0. The CRISPR-Cas Atlas that its own benchmark page uses as the comparator is CC BY-NC 4.0, which is fine for research and a different proposition for a product. If you build a pipeline on the comparison, you inherit two different obligations.
2. **Split on cluster, not on row.** The ladders are published per family at six thresholds. Use the 30% or 50% clusters for the split and report which one, the same way you would report a seed.
3. **Do not turn an annotation into a filter.** Motif presence and length are described as annotations in the methods page. Filtering on them removes 41.6% of Cas9 and changes the length distribution in both tails.
4. **Check metadata coverage per file.** `domain` is complete in the reverse transcriptase catalogue and 14% populated in Cas9. Any stratified sampling plan needs to check that first.
5. **Ask what is deliberately missing.** This release excludes short Cas9 candidates (roughly 400-600 residues) because TnpB and IscB relatives cannot be separated from short Cas9 without operon context, which has not been evaluated. It also carries no attachment sites for recombinases. Both exclusions are stated, and both bound what the data can be used to claim.

The last one is worth dwelling on, because it is the kind of decision a press release would omit. Publishing short RuvC-domain proteins as Cas9 would have inflated the count by an unknown amount and diluted the label. The card says so in a paragraph titled "Short candidates are excluded, and why."

## What the company claims, and what it does not

The numbers that are company claims rather than published comparisons are the interesting ones to hold separate. In a systematic sample of 500,052 representatives, Mandrake reports that 59.4% had no qualifying match in UniRef50 at 50% identity and 81.7% had no qualifying match in UniRef90 at 90% identity, both under an 80% coverage requirement. Its comparison table puts the 100% identity set at 4.9× UniRef100, the 90% set at 3.9× and the 50% set at 4.7×.

The coverage settings differ between the two sides: TerraBase uses 80% alignment coverage at 50% identity and 90% at 90% identity, UniRef uses 80% at both. The Times of India's write-up records the company's own caveat that selection and clustering methods differ. Treat the multipliers as a stated comparison under stated procedures, which is exactly how the company's blog labels them, rather than as a settled fact about sequence space.

The same write-up reports a recombinase generation test: two Evo 2 models, one trained on recombinase coding sequences paired with their predicted DNA recognition sites and one on public coding sequences alone, each generating 192 candidates, with 48 from the first passing computational sequence and domain checks against 6 from the second. That is a computational filter, not an assay. The company says laboratory testing is needed to assess activity, and that wet-lab results from its own semi-automated lab will be shared later.

For a builder, none of that changes what the download is: 5.45 million sequences with provenance, a documented format, published cluster ladders, and honest notes on what is not included.

## How to use it

Download one family, not the whole release. The reverse transcriptase catalogue is 55.6 MB compressed and 211,820 records, which fits in memory on a laptop and is a reasonable first contact with the schema. Check the counts against the README before you build anything downstream of them, then pick your split threshold from the ladder and record it.

If you are working with Cas9 specifically, start from the ≥800 residue tier rather than the whole file and read the exclusions paragraph first, since the short-candidate set that was withheld is where TnpB-adjacent relatives live. If you are working on gene-editing cargo or integrases, the large serine recombinase subset is the one with the clearest gap against the public literature: 283,214 proteins against Yarnall et al.'s 25,614 attachment-site-confirmed integrases, with the attachment site column left empty here.

## Key takeaways

| Question | What the release shows |
|---|---|
| What is in the box | 5,450,466 proteins across four families, 1.47 GB compressed, CC BY 4.0 |
| Share of the headline | 0.494% of the 1.10 billion representative records; the rest stays proprietary |
| Row to lineage | 117.6 Cas9 rows per 30% cluster against 22.1 for reverse transcriptase |
| Strongest comparison | Cas9 at 30% identity, 1,883 clusters against 350, measured on both sides |
| Weakest comparison | Viral reverse transcriptases at 90% identity, 0.71× against Zheng 2025 |
| Annotation trap | Motif presence covers 58.41% of Cas9 and shifts the length tails when used as a filter |
| Metadata gap | `domain` is 14.0% populated in Cas9, complete in reverse transcriptase |
| Deliberate exclusion | Short Cas9 candidates (TnpB and IscB ambiguity), recombinase attachment sites |
| What the counts reproduce | Record totals, length statistics, motif shares and tier counts, verified by parsing |

## References

- The Hindu, Bengaluru start-up builds vast database linking DNA and protein data, open-sources key protein catalogues, 10 December 2026 — https://www.thehindu.com/news/cities/bangalore/bengaluru-start-up-builds-vast-database-linking-dna-and-protein-data-open-sources-key-protein-catalogues/article71799914.ece
- The Times of India, Bengaluru startup builds massive DNA database to train biological AI models, 10 December 2026 — https://timesofindia.indiatimes.com/science/bengaluru-startup-builds-massive-dna-database-to-train-biological-ai-models/articleshow/136626638.cms
- The Hindu BusinessLine, Mandrake Bio opens its genome datasets for AI-led gene editing, 10 December 2026 — https://www.thehindubusinessline.com/economy/agri-business/mandrake-bio-opens-its-genome-datasets-for-ai-led-gene-editing/article71799124.ece
- UNI India, Bengaluru firm Mandrake Bio releases massive protein database, 11 December 2026 — https://www.uniindia.com/business-economy/business-mandrake-bio-protein-data-base/273856
- Mandrake TerraBase dataset card and released catalogues, Hugging Face, CC BY 4.0 — https://huggingface.co/datasets/BioMandrake/Mandrake-Terrabase
- Cas9 catalogue methods and benchmarks, including the short-candidate exclusion and the CRISPR-Cas Atlas comparison — https://huggingface.co/datasets/BioMandrake/Mandrake-Terrabase/blob/main/Cas9-TerraBase/BENCHMARKS.md
- Reverse transcriptase catalogue benchmarks, including the viral comparison against Zheng et al. 2025 — https://huggingface.co/datasets/BioMandrake/Mandrake-Terrabase/blob/main/Reverse_Transcriptase-TerraBase/BENCHMARKS.md
- Mandrake Bio, TerraBase blog: representative-record comparisons against the UniRef collections and the 500,052-record sample — https://www.mandrake.bio/blog/mandrake-terrabase/
- Ruffolo JA, Nayfach S, Gallagher J, Bhatnagar A, et al. Design of highly functional genome editors by modelling CRISPR-Cas sequences. Nature 645:518-525, 2025 — https://doi.org/10.1038/s41586-025-09298-z
- Steinegger M, Söding J. MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. Nature Biotechnology 35:1026-1028, 2017 — https://doi.org/10.1038/nbt.3988

## Related posts

- [Two Billion Parameters for the Paper Archive: Reading Amini's Soma-1X Lite](/posts/soma-1x-lite-sovereign-document-ai/) — the same exercise on a model release rather than a dataset
- [Four Bits and a Half: Reading GGUF Blocks and Measuring What Rounding Costs](/posts/four-bits-and-a-half/) — how to check an artifact's own numbers before trusting a headline
- [Seven Countries, One Set of Weights: What 96% Has to Survive at the Border](/posts/crop-model-seven-countries/) — the agritech counterpart, where a shared model meets local priors
- [Satellites Guess, Agents Confirm: Nigeria's Crop Map Starts With Ground Truth](/posts/naps-nigeria-plot-level-crop-map/) — open geodata and what ground truth costs
- [Three Rules and a Ballot Box: Auditing Labeling Functions Before You Train](/posts/weak-supervision-labeling-function-audit/) — the label-audit half of a data-quality review
