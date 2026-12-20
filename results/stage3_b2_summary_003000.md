| model | ckpt | libero_spatial | libero_object | libero_goal | libero_10 | macro_avg | avg_chunk_ms | peak_vram_gb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pi05_base (Zero-Shot Anchor) | pretrained | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/40) | 300.4 | 8.87 |
| VLM+Expert LoRA (10.3M, 0.25%) | 003000 | 30.0% (3/10) | 30.0% (3/10) | 0.0% (0/10) | 20.0% (2/10) | 20.0% (8/40) | 429.6 | 8.91 |
| Freeze VLM (693.4M, 16.74%) | 003000 | 0.0% (0/10) | 0.0% (0/10) | 10.0% (1/10) | 0.0% (0/10) | 2.5% (1/40) | 313.0 | 8.87 |
| pi05_libero_finetuned (Official Full FT Upper Bound) | official | 100.0% (10/10) | 90.0% (9/10) | 100.0% (10/10) | 100.0% (10/10) | 97.5% (39/40) | 301.6 | 8.87 |