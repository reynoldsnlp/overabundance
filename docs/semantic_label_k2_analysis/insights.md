# Semantic Label k=2 Analysis

Generated: 2026-11-13T20:51:05
Rows analyzed: 1960
Models: Qwen_Qwen2.5-32B, answerdotai_ModernBERT-base, bert_base_uncased, kanishka_GlossBERT

## Overall Correlation Highlights

- Strongest overall Spearman association with `p_eq`: `k2_form_var_ratio` (rho=-0.233, Pearson=-0.183, n=1792). Higher k=2 / form variance ratio tends to line up with lower p_eq.
- Strongest ratio-based association with `p_eq`: `k2_form_var_ratio` (rho=-0.233, n=1792). Higher k=2 / form variance ratio tends to line up with lower p_eq.

- Strongest overall Spearman association with `p_cat`: `k2_sil` (rho=-0.240, Pearson=-0.266, n=1960). Higher k=2 silhouette tends to line up with lower p_cat.
- Strongest ratio-based association with `p_cat`: `k2_form_sil_ratio` (rho=-0.231, n=1792). Higher k=2 / form silhouette ratio tends to line up with lower p_cat.

## Cond_type Contrasts

- Median `k2_sil` by `cond_type`: no_cond=0.281, prob=0.262, cat=0.148.
- Median `k2_form_sil_ratio` by `cond_type`: no_cond=1.000, cat=1.000, prob=1.000.
- Median `k2_var_mean` by `cond_type`: prob=62.252, no_cond=62.192, cat=57.164.
- Median `k2_form_var_ratio` by `cond_type`: no_cond=1.000, cat=1.000, prob=1.000.

## Strongest Model x Embed Slices

- `answerdotai_ModernBERT-base | orig` with `k2_form_var_ratio` vs `p_eq`: Spearman rho=-0.473, Pearson r=-0.270, n=224.
- `answerdotai_ModernBERT-base | delta` with `all_var` vs `p_eq`: Spearman rho=0.436, Pearson r=0.275, n=245.
- `answerdotai_ModernBERT-base | orig` with `k2_form_sil_ratio` vs `p_eq`: Spearman rho=0.351, Pearson r=0.302, n=224.

- `answerdotai_ModernBERT-base | delta` with `all_var` vs `p_cat`: Spearman rho=-0.490, Pearson r=-0.442, n=245.
- `answerdotai_ModernBERT-base | orig` with `k2_form_var_ratio` vs `p_cat`: Spearman rho=0.456, Pearson r=0.755, n=224.
- `bert_base_uncased | delta` with `k2_sil` vs `p_cat`: Spearman rho=-0.439, Pearson r=-0.517, n=245.
