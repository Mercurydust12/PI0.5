| exp_id | batch | model | suite | ood_mode | success_pct | n_success | delta_vs_clean | vis_l1_diff | lang_rewrites | chunk_ms | peak_vram_gb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2_ft_spatial_clean | B1 | finetuned | libero_spatial | clean | 100.0 | 10/10 | 0.0% (Ref) | 0.0 | 0 | 294.7 | 8.87 |
| S2_ft_object_clean | B1 | finetuned | libero_object | clean | 90.0 | 9/10 | 0.0% (Ref) | 0.0 | 0 | 297.16 | 8.87 |
| S2_ft_goal_clean | B1 | finetuned | libero_goal | clean | 100.0 | 10/10 | 0.0% (Ref) | 0.0 | 0 | 296.87 | 8.87 |
| S2_ft_libero10_clean | B1 | finetuned | libero_10 | clean | 100.0 | 10/10 | 0.0% (Ref) | 0.0 | 0 | 317.71 | 8.87 |
| S2_ood_sp_vis_light | B2 | finetuned | libero_spatial | vis_light | 100.0 | 10/10 | +0.0% | 0.235 | 0 | 297.4 | 8.87 |
| S2_ood_sp_vis_noise | B2 | finetuned | libero_spatial | vis_noise | 100.0 | 10/10 | +0.0% | 0.0632 | 0 | 298.06 | 8.87 |
| S2_ood_sp_vis_occlude | B2 | finetuned | libero_spatial | vis_occlude | 90.0 | 9/10 | -10.0% | 0.0517 | 0 | 302.24 | 8.87 |
| S2_ood_sp_lang_para | B2 | finetuned | libero_spatial | lang_para | 100.0 | 10/10 | +0.0% | 0.0 | 1055 | 297.01 | 8.87 |
| S2_ood_sp_vis_lang | B2 | finetuned | libero_spatial | vis_lang | 80.0 | 8/10 | -20.0% | 0.1804 | 1826 | 299.85 | 8.87 |
| S2_ood_l10_vis_light | B3 | finetuned | libero_10 | vis_light | 90.0 | 9/10 | -10.0% | 0.117 | 0 | 296.11 | 8.87 |
| S2_ood_l10_vis_noise | B3 | finetuned | libero_10 | vis_noise | 100.0 | 10/10 | +0.0% | 0.0621 | 0 | 300.53 | 8.87 |
| S2_ood_l10_vis_occlude | B3 | finetuned | libero_10 | vis_occlude | 30.0 | 3/10 | -70.0% | 0.0227 | 0 | 305.29 | 8.87 |
| S2_ood_l10_lang_para | B3 | finetuned | libero_10 | lang_para | 100.0 | 10/10 | +0.0% | 0.0 | 2508 | 297.87 | 8.87 |
| S2_base_spatial_clean | B4 | base | libero_spatial | clean | 0.0 | 0/10 | -100.0% | 0.0 | 0 | 299.47 | 8.872 |
| S2_base_object_clean | B4 | base | libero_object | clean | 0.0 | 0/10 | -90.0% | 0.0 | 0 | 301.05 | 8.872 |
| S2_base_goal_clean | B4 | base | libero_goal | clean | 0.0 | 0/10 | -100.0% | 0.0 | 0 | 302.96 | 8.872 |
| S2_base_libero10_clean | B4 | base | libero_10 | clean | 0.0 | 0/10 | -100.0% | 0.0 | 0 | 298.04 | 8.872 |