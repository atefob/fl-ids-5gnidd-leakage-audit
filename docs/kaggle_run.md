# Running the study on Kaggle

1. Create a new notebook. Settings → Accelerator → **GPU T4 x2**.
2. Add Input → search `5g-nidd` → add the 5G-NIDD dataset that contains `Combined.csv`.
3. Upload this repository (or just `src/university_v5_engine.py`) as a private Kaggle dataset and add it as an input.
4. Cell 1 — locate files and check the code:

```python
import glob, os
E_SRC = glob.glob('/kaggle/input/**/university_v5_engine.py', recursive=True)[0]
CSV   = glob.glob('/kaggle/input/**/Combined.csv', recursive=True)[0]
!cp "{E_SRC}" /kaggle/working/
!python -m py_compile /kaggle/working/university_v5_engine.py && echo "code OK"
print(CSV)
```

5. Cell 2 — full study (do not run interactively; use Save Version → Save & Run All):

```python
!python /kaggle/working/university_v5_engine.py --csv "{CSV}" --out /kaggle/working --phase all --split dedup
```

6. When the log shows `ALL DONE`, download `v5_results.zip` from the Output tab.

**Resuming.** Add the output of the interrupted notebook version as an input and append
`--previous /kaggle/input/<path-to-folder-containing-v5_tune>` to the command in Cell 2.
Finished runs are restored from their checkpoints; a run is restored only if its configuration, seed and full
manifest (dataset hash, engine hash, software versions, GPU) match.

**Timing (Tesla T4).** Tuning ≈ 1.4 h (84 runs); confirmation ≈ 1.5 h (100 runs, including 10 centralized); diagnostics ≈ 0.3 h (18 runs), plus a few minutes of data loading per phase.
The weekly free GPU quota on Kaggle is 30 h.
