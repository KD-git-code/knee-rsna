# Kaggle Pull Summary — `krishnealdutta/08-ensemble-submit`

- **Pulled at:** 2026-12-28T18:58:25+05:30
- **Local Git SHA:** `4de8090` (dirty=True)
- **Destination:** `C:\Users\Hp\dev\python\genai\RSNA\models\20261228_185818_08-ensemble-submit_4de8090`
- **Files downloaded:** 4

## Artifacts
- `08-ensemble-submit.log` (0.01 MB)
- `ensemble_config.json` (0.00 MB)
- `submission.csv` (0.00 MB)
- `test_probs_by_model.npz` (0.00 MB)

## Parsed Log Tail
### `08-ensemble-submit.log`
```text
[ 6634.1s stdout]   Effusion                        : 0.7351
[ 6634.1s stdout]   Synovitis                       : 0.4778
[ 6634.1s stdout]   Baker's                         : 0.3598
[ 6634.1s stdout]   Contusion                       : 0.2677
[ 6634.1s stdout]   Fracture                        : 0.0445
[ 6634.3s stdout] Test studies: 3 | Test series rows: 15
[ 6722.4s stdout] [build_model] convnext_small.fb_in22k_ft_in1k | raw_dim=768 -> proj_dim=256 | pool=slot_concat | ch=gray3 | trainable=50,246,010/50,246,010 (100.00%) | CNN-finetune(last -1 stages, 49,454,688 params) | dual_scale=True | bigru=False | drop_path=0.1 | contrastive=False
[ 6723.1s stdout] [infer] Loaded best_weak_model.pt (convnext_small.fb_in22k_ft_in1k, pool=slot_concat) with EMA weights+buffers applied
[ 6737.3s stdout] [build_model] resnet50d | raw_dim=2048 -> proj_dim=256 | pool=slot_concat | ch=gray3 | trainable=24,648,826/24,648,826 (100.00%) | CNN-finetune(last -1 stages, 23,527,264 params) | dual_scale=True | bigru=False | drop_path=0.0 | contrastive=False
[ 6737.7s stdout] [infer] Loaded best_weak_model.pt (resnet50d, pool=slot_concat) with EMA weights+buffers applied
[ 6742.6s stdout] [build_model] vit_small_patch16_dinov3.lvd1689m | raw_dim=384 -> proj_dim=256 | pool=slot_concat | ch=gray3 | trainable=2,021,914/23,608,858 (8.56%) | LoRA=1,179,648 (48 layers) | dual_scale=True | bigru=False | drop_path=0.0 | contrastive=True
[ 6742.6s stdout] [infer] Loaded best_weak_model.pt (vit_small_patch16_dinov3.lvd1689m, pool=slot_concat) with EMA weights+buffers applied
[ 6742.6s stdout] [predict_multi_model_shared_io] Shared DICOM pass for ['convnext_small', 'resnet50d', 'dinov3_small'] (dual_scale=True, fov=180.0mm, keep_full_k=True, 4-view TTA=True)
[ 6759.7s stdout] Shared-I/O inference completed in 125.3s (0.02 studies/sec)
[ 6759.7s stdout] Saved raw per-model test probabilities to /kaggle/working/test_probs_by_model.npz
[ 6759.7s stdout] [validate_submission] PASSED — shape=(3, 13), 0 NaNs, all values in [0, 1]
[ 6759.7s stdout]                     mean     std     min     max
[ 6759.7s stdout] ACL               0.1431  0.2142  0.0138  0.3903
[ 6759.7s stdout] MCL               0.1179  0.0938  0.0477  0.2244
[ 6759.7s stdout] Medial Meniscus   0.4189  0.2228  0.2301  0.6646
[ 6759.7s stdout] Lateral Meniscus  0.1597  0.0067  0.1553  0.1674
[ 6759.7s stdout] Medial OA         0.5167  0.0198  0.4964  0.5358
[ 6759.7s stdout] Lateral OA        0.2595  0.0108  0.2520  0.2719
[ 6759.7s stdout] PF OA             0.4959  0.1971  0.3590  0.7218
[ 6759.7s stdout] Effusion          0.4452  0.1348  0.3194  0.5874
[ 6759.7s stdout] Synovitis         0.4288  0.2400  0.2439  0.7000
[ 6759.7s stdout] Baker's           0.4258  0.1830  0.2533  0.6178
[ 6759.7s stdout] Contusion         0.3089  0.3078  0.1236  0.6642
[ 6759.7s stdout] Fracture          0.0489  0.0329  0.0293  0.0869
[ 6759.7s stdout] Saved submission to /kaggle/working/submission.csv (0.7 KB)
[ 6764.9s stderr] /usr/local/lib/python3.13/dist-packages/mistune.py:435: SyntaxWarning: invalid escape sequence '\|'
[ 6764.9s stderr]   cells[i][c] = re.sub('\\\\\|', '|', cell)
[ 6765.0s stderr] /usr/local/lib/python3.13/dist-packages/nbconvert/filters/filter_links.py:36: SyntaxWarning: invalid escape sequence '\_'
[ 6765.0s stderr]   text = re.sub(r'_', '\_', text) # Escape underscores in display text
[ 6766.2s stderr] [NbConvertApp] Converting notebook __notebook__.ipynb to notebook
[ 6766.3s stderr] [NbConvertApp] Writing 143807 bytes to __notebook__.ipynb
[ 6769.3s stderr] [NbConvertApp] Converting notebook __notebook__.ipynb to html
[ 6769.8s stderr] [NbConvertApp] Support files will be in __results___files/
[ 6769.8s stderr] [NbConvertApp] Making directory __results___files
[ 6769.8s stderr] [NbConvertApp] Writing 351018 bytes to __results__.html
```
