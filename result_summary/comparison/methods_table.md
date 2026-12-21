# Spatial method comparison

✓ yes · ✗ no; documented optional features count. **+ FDR**: false discovery rate correction. Squidpy, histoCAT: neighborhood enrichment. CellCharter: niches and enrichment. Cellular neighborhoods, CytoCommunity, SpatialTopic: region discovery.

| Method | Spatial arrangement? | Direction? | High-order rules? | High-order filtering? | Avoidance? | P-value vs. shuffle? | Fixed structure in shuffle? | Unsupervised? | What it adds |
|---|---|---|---|---|---|---|---|---|---|
| **Rules (ours)** | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ + FDR | ✓ | ✓ | — |
| [Squidpy](https://doi.org/10.1038/s41592-021-01358-2) (Palla, 2022) | ✗ | ✓ ¹ | ✗ | ✗ | ✓ | ✗ ² | ✗ | ✓ | Ripley's L, F and G; co-occurrence curves; ligand–receptor |
| [histoCAT](https://doi.org/10.1038/nmeth.4391) (Schapiro, 2017) | ✗ | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | Interactive image exploration |
| [CellCharter](https://doi.org/10.1038/s41588-023-01588-4) (Varrone, 2024) | ✗ | ✓ | ✗ | ✗ | ✓ | ✓ ² | ✗ | ✓ | Niches from markers; niche shape |
| [Cellular neighborhoods](https://doi.org/10.1016/j.cell.2020.07.005) (Schürch, 2020) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | Region label for every cell |
| [CytoCommunity](https://doi.org/10.1038/s41592-023-02124-2) (Hu, 2024) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ ³ | Region label for every cell |
| [SpatialTopic](https://doi.org/10.1038/s41467-025-61821-y) (Peng, 2025) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | Regions on whole slides (up to ~1 million cells) |
| [FDPMining](https://doi.org/10.1038/s42003-026-09923-1) (Zhao, 2026) | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ ³ | Exact grid position of each type |
| [SMORE](https://doi.org/10.1186/s13059-024-03467-5) (Samadi, 2025) | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✓ | ✓ | Cell order along paths; 3D |
| [TrimNN](https://doi.org/10.1038/s41467-025-63141-7) (Yu, 2025) | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ ² | ✗ | ✓ ³ | Motif shape; repeated types; large motifs |
| [SPACE](https://doi.org/10.1073/pnas.2412146122) (Schrom, 2025) | ✗ | ✗ | ✓ | ✓ | ✓ ⁴ | ✓ + FDR | ✗ | ✓ | Marker levels; 3D; several radii |
| [SpaCEy](https://doi.org/10.1038/s41467-026-77924-z) (Rifaioglu, 2026) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | Marker levels; survival prediction |

**Definitions**

- **Spatial arrangement:** the pattern records grid positions, cell order or motif shape. Using a spatial graph alone does not count.
- **Direction:** A→B and B→A are scored separately.
- **High-order rules:** named combinations of 3+ cell types. Regions and niches do not count.
- **High-order filtering:** a built-in test of whether a 3+ type rule adds to its simpler parts. Ours fixes the types of each simpler rule in the shuffle; SPACE uses interaction information.
- **P-value vs. shuffle:** a p-value for each pattern against tissues with shuffled cell labels.
- **Fixed structure in shuffle:** chosen cell types (e.g., epithelium) keep their positions while the other labels are shuffled.
- **Unsupervised:** no condition or outcome labels needed; cell types may still be required.

**Notes**

1. Squidpy: only on a nearest-neighbor graph, whose edges are one-way; its radius and Delaunay graphs give the same score both ways. Our loader uses its default six-nearest-neighbor graph.
2. Squidpy reports z-scores; CellCharter's p-values are [optional](https://cellcharter.readthedocs.io/en/stable/generated/cellcharter.gr.nhood_enrichment.html); TrimNN's p-values compare conditions, not shuffled tissue.
3. CytoCommunity also has a supervised mode. TrimNN uses a model pretrained on synthetic data. FDPMining needs condition labels.
4. SPACE: its score has no sign; cell mixes found less often than chance show up in its follow-up plots.
