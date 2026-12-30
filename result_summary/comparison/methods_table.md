# Comparison of spatial methods

CellRelate scores directional cell-type associations, including A → {B, C} and {A, B} → C. It tests higher-order rules by holding the cell types of each simpler rule fixed in turn during label permutation. Direction describes conditioning, without implying causality.

✓ supported · ◐ partial (see notes) · ✗ unsupported · — not applicable or no adjustment reported. The comparison includes documented options. For Squidpy, histoCAT and CellCharter, the scores refer to neighborhood enrichment.

| Method | Arrangement | Direction | ≥3 types | Beyond simpler patterns | Depletion | Spatial null | Test output | Multiple testing | Fixed types | What it adds |
|---|---|---|---|---|---|---|---|---|---|---|
| **Multicellular patterns** | | | | | | | | | | |
| **CellRelate** | ✗ | ✓ | ✓ | ✓ | ✓ | Constrained label shuffling | P value | BH | ✓ | Conditional rules with lift, confidence and conviction |
| [SpatialQuery](https://doi.org/10.64898/2026.04.22.720136) (An, 2026, preprint) | ✗ | ◐ ¹ | ✓ | ✗ | ✗ | Random draws | P value | BH | — | Motif-associated gene and protein expression |
| [SPACE](https://doi.org/10.1073/pnas.2412146122) (Schrom, 2025) | ✗ | ✗ | ✓ | ✓ | ◐ ² | Patch shuffling | z-score, P value | BH | ✗ | Continuous marker levels and 3D data |
| [SMORE](https://doi.org/10.1186/s13059-024-03467-5) (Samadi, 2025) | ✓ | ✗ | ✓ | ✗ | ✗ | Global or local label shuffling | P value | — | ✓ | Cell order along paths in 2D or 3D |
| [TrimNN](https://doi.org/10.1038/s41467-025-63141-7) (Yu, 2025) | ✓ | ✗ | ✓ | ✗ | ✗ | — | — ³ | — | — | Graph motifs with repeated cell types |
| [FDPMining](https://doi.org/10.1038/s42003-026-09923-1) (Zhao, 2026) | ✓ | ✗ ⁴ | ✓ | ✗ | ✗ | — | — | — | — | Condition-specific grid patterns |
| **Pairwise associations** | | | | | | | | | | |
| [CRAWDAD](https://doi.org/10.1038/s41467-024-55700-1) (dos Santos Peixoto, 2025) | ✗ | ✓ | ✗ | — | ✓ | Label shuffling within tiles | z-score | Bonferroni ⁵ | ✗ | Multiscale analysis preserving local cell counts |
| [Squidpy](https://doi.org/10.1038/s41592-021-01358-2) (Palla, 2022) | ✗ | ◐ ⁶ | ✗ | — | ✓ | Label shuffling | z-score | — | ✗ | Co-occurrence curves and spatial statistics |
| [histoCAT](https://doi.org/10.1038/nmeth.4391) (Schapiro, 2017) | ✗ | ✓ | ✗ | — | ✓ | Label shuffling | P value | — | ✗ | Interactive image exploration |
| [CellCharter](https://doi.org/10.1038/s41588-023-01588-4) (Varrone, 2024) | ✗ | ✓ | ✗ | — | ✓ | Label shuffling | [P value](https://cellcharter.readthedocs.io/en/stable/generated/cellcharter.gr.nhood_enrichment.html) | — | ✗ | Marker-based niches and niche shape |
| **Region discovery** | | | | | | | | | | |
| [Cellular neighborhoods](https://doi.org/10.1016/j.cell.2020.07.005) (Schürch, 2020) | — | — | ✗ | — | — | — | — | — | — | Neighborhood labels from local cell composition |
| [CytoCommunity](https://doi.org/10.1038/s41592-023-02124-2) (Hu, 2024) | — | — | ✗ | — | — | — | — | — | — | Unsupervised and condition-specific neighborhoods |

**Definitions**

- **Arrangement** records relative positions, path order or graph topology within a cell-type pattern.
- **Direction** means the default score distinguishes A → B from B → A in one analysis, even on an undirected neighborhood graph. A separate anchor query, directed graph or alternative normalization counts as partial support.
- **≥3 types** means an explicit combination of at least three distinct cell types. A region containing several types alone does not qualify.
- **Beyond simpler patterns** assesses whether a higher-order association adds information beyond lower-order associations. CellRelate uses conditional permutations. SPACE uses interaction information.
- **Depletion** identifies a specific cell-type combination occurring less often than expected under a spatial null.
- **Spatial null** describes what is expected by chance. SpatialQuery models random draws without replacement using the hypergeometric distribution. SPACE randomly regroups contiguous patches into neighborhoods.
- **Test output** lists the P value, z-score or both reported for each association under the spatial null.
- **Multiple testing** lists the adjustment documented for that spatial analysis. BH denotes Benjamini–Hochberg false discovery rate control. A dash indicates no documented adjustment for this analysis or no applicable test.
- **Fixed types** allows selected cell types to retain their exact positions during randomization.

**Notes**

1. [SpatialQuery](https://spatialquery.readthedocs.io/en/latest/examples/single_motif_enrichment.html) tests motifs around a specified anchor type. The reciprocal comparison requires changing the anchor.
2. SPACE shows depletion in follow-up covariation plots. Its interaction information score alone does not identify which combinations are depleted.
3. TrimNN reports adjusted P values for differences in motif abundance across samples. These address a separate question from within-sample spatial enrichment.
4. FDPMining scores pattern → condition. The target is a condition, so this does not count as direction between cell types.
5. CRAWDAD uses a Bonferroni-adjusted z-score cutoff across reference–neighbor pairs by default.
6. [Squidpy neighborhood enrichment](https://squidpy.scverse.org/en/stable/api/squidpy.gr.nhood_enrichment.html) can be asymmetric with directed edges or conditional normalization. Unnormalized counts on symmetric graphs give identical scores in both directions.
