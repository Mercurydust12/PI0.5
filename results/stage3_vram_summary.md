| exp_id | paradigm | bs | status | trainable_M | trainable_pct | loaded_gb | peak_vram_gb | avg_step_s | samples_per_s | loss_start | loss_end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1_freeze_vlm_bs1 | Freeze VLM (Expert Only) | 1 | OK | 693.42 | 16.74% | 8.712 | 12.818 | 0.488 | 2.049 | 0.4049 | 0.3773 |
| P2_freeze_vlm_bs4 | Freeze VLM (Expert Only) | 4 | OK | 693.42 | 16.74% | 8.712 | 12.828 | 1.543 | 2.592 | 0.5534 | 0.3871 |
| P8_freeze_vlm_bs8 | Freeze VLM (Expert Only) | 8 | OK | 693.42 | 16.7356% | 8.712 | 13.92 | 2.995 | 2.671 | 0.469 | 0.42 |
| P3_lora_r16_bs1 | Expert-LoRA Default (r=16) | 1 | OK | 1.35 | 0.033% | 8.712 | 9.069 | 0.437 | 2.288 | 0.3433 | 0.5968 |
| P4_lora_r16_bs4 | Expert-LoRA Default (r=16) | 4 | OK | 1.35 | 0.033% | 8.712 | 10.074 | 1.491 | 2.683 | 0.5525 | 0.4526 |
| P6_lora_all_bs1 | VLM+Expert LoRA (r=16) | 1 | OK | 10.27 | 0.2473% | 8.712 | 9.219 | 0.815 | 1.227 | 0.3478 | 0.5074 |
| P7_lora_all_bs4 | VLM+Expert LoRA (r=16) | 4 | OK | 10.27 | 0.2473% | 8.712 | 10.301 | 2.019 | 1.981 | 0.3549 | 0.622 |
| P9_lora_all_bs8 | VLM+Expert LoRA (r=16) | 8 | OK | 10.27 | 0.2473% | 8.712 | 11.759 | 3.978 | 2.011 | 0.3483 | 0.4061 |
| P5_full_ft_bs1 | Full Fine-Tuning (4.14B) | 1 | OOM | 4143.4 | 100.0% | 8.712 | 21.682 | None | None | None | None |